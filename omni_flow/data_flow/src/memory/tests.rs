use super::*;
use std::{sync::mpsc, time::Duration};
use std::{any::Any, panic::{catch_unwind, AssertUnwindSafe}, sync::atomic::{AtomicUsize, Ordering}};

fn fixture(file: bool) -> (tempfile::TempDir, Arc<MemoryPools>, Location) {
    let dir = tempfile::tempdir().unwrap();
    let transport = Arc::new(MemoryPools::default());
    let location = Location {
        endpoint: "local".into(), epoch: 1, pool: "pins".into(),
        storage: if file { StorageMedium::File { volume: "test".into() } }
            else { StorageMedium::Host { numa: None, pinned: false } },
    };
    if file {
        transport.register_file(location.clone(), &dir.path().join("pages"),
            3, 64, FileDurability::SyncData).unwrap();
    } else { transport.register_host(location.clone(), 3, 64).unwrap(); }
    (dir, transport, location)
}

#[test]
fn physical_io_pin_blocks_reuse_but_not_another_slots_allocation() {
    for file in [false, true] {
        let (_dir, t, loc) = fixture(file);
        let pages = t.allocate_batch(&loc, 64, 2).unwrap();
        let pin = t.pin(&pages[1], Access::Write).unwrap();
        // Entire free batch must fail, including the unpinned first page.
        assert!(matches!(t.free_batch(&pages), Err(DataFlowError::Busy(_))));
        assert!(t.pin(&pages[1], Access::Read).is_err());
        assert!(!matches!(t.copy_batch(&[(pages[1].clone(), pages[1].clone())]), Completion::Complete));
        let (tx, rx) = mpsc::channel();
        let worker = {
            let t = t.clone(); let loc = loc.clone();
            std::thread::spawn(move || { tx.send(t.allocate_batch(&loc, 64, 1).map(|mut batch| batch.remove(0))).unwrap(); })
        };
        // Test-only deadline detects lock leakage; no runtime resource timeout.
        let result = rx.recv_timeout(Duration::from_secs(5));
        pin.write_range(0, &[3; 32]).unwrap();
        pin.write_range(32, &[7; 32]).unwrap();
        pin.flush().unwrap();
        assert!(matches!(t.free_batch(&pages[1..2]), Err(DataFlowError::Busy(_))));
        drop(pin);
        let last = result.expect("allocation blocked behind another slot's IO pin").unwrap();
        worker.join().unwrap();
        assert_eq!(t.read(&pages[1]).unwrap(), [vec![3; 32], vec![7; 32]].concat());
        t.free_batch(&pages).unwrap(); t.free_batch(&[last]).unwrap();
        assert_eq!(t.allocate_batch(&loc, 64, 3).unwrap().len(), 3);
    }
}

#[test]
fn capacity_notifications_follow_successful_batch_free_only() {
    for file in [false, true] {
        let (_dir, pools, location) = fixture(file);
        let other = host_location("unrelated");
        pools.register_host(other.clone(), 1, 64).unwrap();
        let events = pools.capacity_events();
        let revision = events.pool_revision(&location).unwrap();
        let ticket = events.ticket(&location).unwrap();
        let pages = pools.allocate_batch(&location, 64, 3).unwrap();
        assert!(matches!(pools.allocate_batch(&location, 64, 1), Err(DataFlowError::Capacity(_))));
        let pin = pools.pin(&pages[0], Access::Read).unwrap();
        assert!(pools.free_batch(&pages).is_err());
        events.notify(); // scheduler activity cannot pretend to free slots
        assert!(ticket.unchanged());
        assert_eq!(events.pool_revision(&location), Some(revision));
        drop(pin); pools.free_batch(&pages).unwrap();
        assert!(!ticket.unchanged());
        assert_eq!(events.pool_revision(&location), Some(revision + 1));
        assert_eq!(events.pool_revision(&other), Some(0));
        assert!(pools.free_batch(&pages).is_err());
        assert_eq!(events.pool_revision(&location), Some(revision + 1));
    }
}

#[test]
fn physical_read_pins_share_access_and_keep_backing_alive() {
    for file in [false, true] {
        let (_dir, t, loc) = fixture(file);
        let page = t.allocate_batch(&loc, 64, 1).map(|mut batch| batch.remove(0)).unwrap();
        assert!(matches!(t.write(&page, &[41; 64]), Completion::Complete));
        let first = t.pin(&page, Access::Read).unwrap();
        let second = t.pin(&page, Access::Read).unwrap();
        assert!(first.write_range(0, &[1]).is_err());
        assert!(first.read_range(63, &mut [0; 2]).is_err());
        assert!(t.pin(&page, Access::Write).is_err());
        assert!(t.free_batch(std::slice::from_ref(&page)).is_err());
        drop(first); drop(t);
        let mut bytes = [0; 64]; second.read_range(0, &mut bytes).unwrap();
        assert_eq!(bytes, [41; 64]);
        drop(second);
    }
}

fn host_location(pool: &str) -> Location {
    Location { endpoint: "local".into(), epoch: 1, pool: pool.into(),
        storage: StorageMedium::Host { numa: None, pinned: false } }
}

#[test]
fn registration_runs_unlocked_and_failed_or_panicked_setup_is_retryable() {
    let pools = MemoryPools::default();
    let loc = host_location("setup");
    let other = host_location("ready");
    pools.register_host(other.clone(), 2, 64).unwrap();
    assert!(pools.register(loc.clone(), 2, 64, || {
        assert!(matches!(pools.allocate_batch(&loc, 64, 1), Err(DataFlowError::Busy(_))));
        let a = pools.allocate_batch(&other, 64, 1)?;
        pools.free_batch(&a)?;
        Err(DataFlowError::Transfer("injected setup failure".into()))
    }).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| pools.register(loc.clone(), 2, 64, || {
        panic!("injected setup panic");
    }))).is_err());
    pools.register_host(loc.clone(), 2, 64).unwrap();
    assert_eq!(pools.allocate_batch(&loc, 64, 2).unwrap().len(), 2);
}

#[test]
fn registration_reserves_identity_before_expensive_backing_creation() {
    let pools = Arc::new(MemoryPools::default());
    let loc = host_location("once");
    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let worker = {
        let pools = pools.clone(); let loc = loc.clone();
        std::thread::spawn(move || pools.register(loc, 2, 64, || {
            started_tx.send(()).unwrap();
            release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            Ok(Box::new(Host::new(2, 64)))
        }))
    };
    started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let attempts = AtomicUsize::new(0);
    let result = pools.register(loc.clone(), 2, 64, || {
        attempts.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(Host::new(2, 64)))
    });
    release_tx.send(()).unwrap(); worker.join().unwrap().unwrap();
    assert!(matches!(result, Err(DataFlowError::Busy(_))));
    assert_eq!(attempts.load(Ordering::SeqCst), 0);
    assert!(pools.allocate_batch(&loc, 64, 2).is_ok());
}

#[test]
fn later_pool_pin_failure_rolls_back_earlier_pins() {
    let pools = MemoryPools::default();
    let a = host_location("a"); let b = host_location("b");
    pools.register_host(a.clone(), 1, 64).unwrap();
    pools.register_host(b.clone(), 1, 64).unwrap();
    let a = pools.allocate_batch(&a, 64, 1).unwrap().remove(0);
    let b = pools.allocate_batch(&b, 64, 1).unwrap().remove(0);
    let held = pools.pin(&b, Access::Write).unwrap();
    assert!(pools.pin_many(&[(a.clone(), Access::Read), (b.clone(), Access::Write)]).is_err());
    pools.free_batch(&[a]).unwrap();
    drop(held); pools.free_batch(&[b]).unwrap();
}

struct ObservedBacking {
    inner: Host,
    flushes: Arc<AtomicUsize>,
    drops: Arc<AtomicUsize>,
    panic_write: bool,
    fail_flush: bool,
}
impl Drop for ObservedBacking {
    fn drop(&mut self) { self.drops.fetch_add(1, Ordering::SeqCst); }
}
impl Backing for ObservedBacking {
    fn byte_io(&self) -> Option<&dyn ByteStorage> { Some(self) }
}
impl ByteStorage for ObservedBacking {
    fn as_any(&self) -> &dyn Any { self }
    fn read(&self, slot: usize, offset: usize, bytes: &mut [u8]) -> Result<()> {
        self.inner.read(slot, offset, bytes)
    }
    fn write(&self, slot: usize, offset: usize, bytes: &[u8]) -> Result<()> {
        assert!(!self.panic_write, "injected IO panic");
        self.inner.write(slot, offset, bytes)
    }
    fn flush(&self) -> Result<()> {
        self.flushes.fetch_add(1, Ordering::SeqCst);
        if self.fail_flush { return Err(DataFlowError::Transfer("injected flush failure".into())); }
        Ok(())
    }
}
fn observed(pools: &MemoryPools, loc: Location, panic_write: bool, fail_flush: bool)
    -> (Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let flushes = Arc::new(AtomicUsize::new(0)); let drops = Arc::new(AtomicUsize::new(0));
    pools.register(loc, 3, 64, || Ok(Box::new(ObservedBacking {
        inner: Host::new(3, 64), flushes: flushes.clone(), drops: drops.clone(), panic_write, fail_flush,
    }))).unwrap();
    (flushes, drops)
}

#[test]
fn batch_copy_flushes_once_and_safe_failure_releases_every_pin() {
    for fail_flush in [false, true] {
        let pools = MemoryPools::default();
        let source = host_location("source"); let target = host_location("target");
        pools.register_host(source.clone(), 1, 64).unwrap();
        let (flushes, drops) = observed(&pools, target.clone(), false, fail_flush);
        let source = pools.allocate_batch(&source, 64, 1).unwrap().remove(0);
        let targets = pools.allocate_batch(&target, 64, 3).unwrap();
        assert!(matches!(pools.write(&source, &[12; 64]), Completion::Complete));
        let outcome = pools.copy_batch(&targets.iter().map(|t| (source.clone(), t.clone())).collect::<Vec<_>>());
        assert_eq!(matches!(outcome, Completion::Complete), !fail_flush);
        assert_eq!(flushes.load(Ordering::SeqCst), 1);
        if !fail_flush { for t in &targets { assert_eq!(pools.read(t).unwrap(), vec![12; 64]); } }
        pools.free_batch(&targets).unwrap(); pools.free_batch(&[source]).unwrap();
        drop(pools); assert_eq!(drops.load(Ordering::SeqCst), 1);
    }
}

#[test]
fn abandoned_or_unknown_io_retains_backing_and_quarantines_shared_readers() {
    for explicit_unknown in [false, true] {
        let pools = MemoryPools::default(); let loc = host_location("unknown");
        let (_, drops) = observed(&pools, loc.clone(), false, false);
        let a = pools.allocate_batch(&loc, 64, 1).unwrap().remove(0);
        let existing_reader = pools.pin(&a, Access::Read).unwrap();
        let guard = IoGuard::new(vec![pools.pin(&a, Access::Read).unwrap()]);
        if explicit_unknown { guard.finish(Completion::Unknown("missing fence".into())); }
        else { drop(guard); }
        assert!(matches!(pools.free_batch(std::slice::from_ref(&a)), Err(DataFlowError::Quarantined(_))));
        assert!(existing_reader.read_range(0, &mut [0; 1]).is_err());
        // Another slot still progresses; quarantining is not a global mutex.
        assert!(pools.allocate_batch(&loc, 64, 2).is_ok());
        drop(existing_reader); drop(pools);
        assert_eq!(drops.load(Ordering::SeqCst), 0, "uncertain IO must retain actual backing");
    }
}

#[test]
fn io_unwind_cannot_make_source_or_target_reusable() {
    let pools = MemoryPools::default();
    let source = host_location("source"); let target = host_location("panic");
    pools.register_host(source.clone(), 1, 64).unwrap();
    let (_, drops) = observed(&pools, target.clone(), true, false);
    let source = pools.allocate_batch(&source, 64, 1).unwrap().remove(0);
    let target = pools.allocate_batch(&target, 64, 1).unwrap().remove(0);
    // The native blocking IO owner catches the syscall-lane panic. Its lost
    // result is Unknown, never a safe failure or permission to reuse either pin.
    assert!(matches!(pools.copy_batch(&[(source.clone(), target.clone())]), Completion::Unknown(_)));
    for allocation in [source, target] {
        assert!(matches!(pools.free_batch(&[allocation]), Err(DataFlowError::Quarantined(_))));
    }
    drop(pools); assert_eq!(drops.load(Ordering::SeqCst), 0);
}

#[test]
fn opaque_backing_shares_slots_without_pretending_to_support_host_byte_io() {
    // Contract fixture, NOT a GPU implementation or hardware test.
    struct OpaqueBacking;
    impl Backing for OpaqueBacking {}
    let pools = MemoryPools::default(); let loc = host_location("host");
    let opaque = Location { storage: StorageMedium::Device { device: 0 }, ..host_location("opaque") };
    pools.register_host(loc.clone(), 2, 64).unwrap();
    pools.register(opaque.clone(), 1, 64, || Ok(Box::new(OpaqueBacking))).unwrap();
    let host = pools.allocate_batch(&loc, 64, 2).unwrap();
    let device = pools.allocate_batch(&opaque, 64, 1).unwrap();
    assert!(matches!(pools.write(&host[0], &[17; 64]), Completion::Complete));
    assert!(matches!(pools.copy_batch(&[
        (host[0].clone(), host[1].clone()), (host[0].clone(), device[0].clone()),
    ]), Completion::FailedSafe(_)));
    assert_eq!(pools.read(&host[1]).unwrap(), vec![0; 64]);
    assert!(pools.read(&device[0]).is_err());
    pools.free_batch(&host).unwrap(); pools.free_batch(&device).unwrap();
}

#[test]
fn nonblocking_read_preserves_multislot_bytes_and_releases_pins() {
    for file in [false,true] {
        let (_dir,pools,location)=fixture(file);
        let page=pools.allocate_buffers(&location,&[(150,1)]).unwrap().remove(0);
        let expected=(0..150).map(|i|i as u8).collect::<Vec<_>>();
        assert!(matches!(pools.write(&page,&expected),Completion::Complete));
        let ready=pools.try_read(&page).unwrap();
        if !file {assert!(ready.is_some());}
        assert_eq!(ready.unwrap_or_else(||pools.read(&page).unwrap()),expected);
        pools.free_batch(std::slice::from_ref(&page)).unwrap();
        assert!(pools.try_read(&page).is_err());
    }
}

#[test]
fn split_storage_pins_keep_duplicate_readers_and_release_distinct_allocations() {
    for file in [false,true] {
        let (_dir,pools,location)=fixture(file);
        let allocations=pools.allocate_batch(&location,64,2).unwrap();
        assert!(pools.pin_many(&[(allocations[0].clone(),Access::Read),
            (allocations[0].clone(),Access::Write)]).is_err());
        let mut pins=pools.pin_many(&[(allocations[0].clone(),Access::Read),
            (allocations[0].clone(),Access::Read),(allocations[1].clone(),Access::Read)]).unwrap();
        drop(pins.remove(0));
        assert!(matches!(pools.free_batch(&allocations[..1]),Err(DataFlowError::Busy(_))));
        drop(pins.remove(0));
        pools.free_batch(&allocations[..1]).unwrap();
        assert!(matches!(pools.free_batch(&allocations[1..]),Err(DataFlowError::Busy(_))));
        drop(pins);
        pools.free_batch(&allocations[1..]).unwrap();
        assert_eq!(pools.usage(&location).unwrap().available,3);
    }
}

fn copy_binding()->crate::memory::CopyBackingBinding {
    crate::memory::CopyBackingBinding {deployment_id:"deployment".into(),group_id:"group".into(),layout_id:"layout".into(),master_endpoint:"master".into(),master_epoch:1}
}
#[test]
fn copy_only_backing_has_no_slot_authority_or_capacity_inventory() {
    use crate::memory::PhysicalPoolConfig;
    let dir=tempfile::tempdir().unwrap();let pools=MemoryPools::default();
    let owned=Location {endpoint:"local".into(),epoch:1,pool:"a-owner".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
    pools.register_host(owned.clone(),3,8).unwrap();
    let allocation=pools.allocate_batch(&owned,8,1).unwrap().remove(0);
    for file in [false,true] {
        let member=Location {pool:"z-member".into(),storage:if file {StorageMedium::File {volume:"cold".into()}} else {owned.storage.clone()},..owned.clone()};
        let config=if file {PhysicalPoolConfig::File {directory:dir.path().into(),durability:FileDurability::SyncData}} else {PhysicalPoolConfig::Host};
        let revision=pools.events.observe();
        pools.register_copy_backing(member.clone(),3,8,config.clone(),copy_binding(),None).unwrap();
        pools.register_copy_backing(member.clone(),3,8,config,copy_binding(),None).unwrap();
        assert!(pools.pool(&member).unwrap().authority.local().is_none());
        assert!(pools.events.ticket(&member).is_none());assert_eq!(pools.events.observe(),revision);
        assert!(pools.usage(&member).is_err());assert!(pools.load(&member,Duration::from_secs(1)).is_err());
        assert!(pools.allocate_batch(&member,8,1).is_err());
        assert!(pools.allocate_buffers(&member,&[(8,1)]).is_err());
        assert!(pools.allocate_requests(&member,8,&[1]).is_err());
        assert!(pools.reserve_pool_prefix(&member,1).is_err());
        assert!(pools.bind_aligned_group(&[owned.clone(),member.clone()]).is_err());
        assert!(pools.allocate_group(&[(owned.clone(),8,1),(member.clone(),8,1)]).is_err());
        assert_eq!(pools.usage(&owned).unwrap().available,2);
        let mut forged=allocation.clone();forged.location=member.clone();
        assert!(pools.pin_many(&[(allocation.clone(),Access::Write),(forged.clone(),Access::Write)]).is_err());
        assert!(pools.pin(&allocation,Access::Write).is_ok(),"failed member pin releases earlier pins");
        assert!(pools.free_group(&[allocation.clone(),forged.clone()]).is_err());
        assert!(pools.free_batch(&[forged.clone()]).is_err());
        assert!(pools.retain_allocations(&[forged],&[0]).is_err());
        if !file {
            assert!(pools.register_host(member.clone(),3,8).is_err(),"cannot add an allocator by replay");
            let mapping=pools.map_pool(&member).unwrap();
            assert!(matches!(pools.retire(&member),Err(DataFlowError::Busy(_))));
            drop(mapping);
        }
        pools.retire(&member).unwrap();assert_eq!(pools.events.observe(),revision);
    }
    assert!(pools.register_copy_backing(owned.clone(),3,8,PhysicalPoolConfig::Host,copy_binding(),None).is_err());
    pools.free_batch(&[allocation]).unwrap();pools.retire(&owned).unwrap();
}
#[test]
fn copy_only_invalid_registration_never_reserves_identity() {
    use crate::memory::PhysicalPoolConfig;
    let pools=MemoryPools::default();
    let location=Location {endpoint:"local".into(),epoch:1,pool:"member".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
    for (slots,bytes,config) in [(0,8,PhysicalPoolConfig::Host),(1,0,PhysicalPoolConfig::Host),
        (usize::MAX,8,PhysicalPoolConfig::Host),(1,8,PhysicalPoolConfig::DeviceOnDemand {kind:crate::memory::DeviceKind::Cuda}),(1,8,PhysicalPoolConfig::Device {kind:crate::memory::DeviceKind::Cuda})] {
        assert!(pools.register_copy_backing(location.clone(),slots,bytes,config,copy_binding(),None).is_err());
        assert!(pools.pool(&location).is_err());
    }
    pools.register_copy_backing(location.clone(),2,8,PhysicalPoolConfig::Host,copy_binding(),None).unwrap();
    pools.retire(&location).unwrap();
}
#[test]
#[ignore = "requires a real CUDA device; execute explicitly after CPU tests"]
fn copy_only_device_backing_keeps_mapping_without_allocator() {
    let pools=MemoryPools::default();
    let location=Location {endpoint:"local".into(),epoch:1,pool:"member-gpu".into(),storage:StorageMedium::Device {device:0}};
    pools.register_copy_backing(location.clone(),4,256,crate::memory::PhysicalPoolConfig::Device {kind:crate::memory::DeviceKind::Cuda},copy_binding(),None).unwrap();
    assert!(pools.pool(&location).unwrap().authority.local().is_none());assert!(pools.events.ticket(&location).is_none());
    assert!(pools.allocate_batch(&location,256,1).is_err());
    let mapping=pools.map_pool(&location).unwrap();
    assert!(matches!(pools.retire(&location),Err(DataFlowError::Busy(_))));
    drop(mapping);pools.retire(&location).unwrap();
}

#[test]
fn copy_backing_cannot_change_management_identity_until_physical_retirement() {
    use crate::memory::PhysicalPoolConfig;
    let pools=MemoryPools::default();
    let location=Location {endpoint:"local".into(),epoch:1,pool:"bound-member".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
    let original=copy_binding();
    pools.register_copy_backing(location.clone(),2,8,PhysicalPoolConfig::Host,original.clone(),None).unwrap();
    let mapping=pools.map_pool(&location).unwrap();
    for field in 0..5 {
        let mut changed=original.clone();
        match field {
            0=>changed.deployment_id="other-deployment".into(),
            1=>changed.group_id="other-group".into(),
            2=>changed.layout_id="other-layout".into(),
            3=>changed.master_endpoint="other-master".into(),
            _=>changed.master_epoch+=1,
        }
        assert!(pools.register_copy_backing(location.clone(),2,8,PhysicalPoolConfig::Host,changed,None).is_err());
        assert_eq!(pools.pool(&location).unwrap().authority.binding(),Some(&original));
        assert!(matches!(pools.retire(&location),Err(DataFlowError::Busy(_))));
    }
    pools.register_copy_backing(location.clone(),2,8,PhysicalPoolConfig::Host,original.clone(),None).unwrap();
    drop(mapping);pools.retire(&location).unwrap();
    let mut next=original;next.master_epoch+=1;
    pools.register_copy_backing(location.clone(),2,8,PhysicalPoolConfig::Host,next.clone(),None).unwrap();
    assert_eq!(pools.pool(&location).unwrap().authority.binding(),Some(&next));
    assert!(pools.allocate_batch(&location,8,1).is_err());pools.retire(&location).unwrap();
}
#[test]
fn invalid_copy_binding_never_installs_physical_identity() {
    use crate::memory::PhysicalPoolConfig;
    let pools=MemoryPools::default();
    let location=Location {endpoint:"local".into(),epoch:1,pool:"binding".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
    for field in 0..7 {
        let mut binding=copy_binding();
        match field {
            0=>binding.deployment_id.clear(),1=>binding.group_id.clear(),2=>binding.layout_id.clear(),
            3=>binding.master_endpoint.clear(),4=>binding.master_epoch=0,
            5=>binding.group_id="bad\0group".into(),_=>binding.layout_id="x".repeat(2049),
        }
        assert!(pools.register_copy_backing(location.clone(),2,8,PhysicalPoolConfig::Host,binding,None).is_err());
        assert!(pools.pool(&location).is_err());assert!(pools.events.ticket(&location).is_none());
    }
    let mut wire=serde_json::to_value(copy_binding()).unwrap();wire.as_object_mut().unwrap().remove("master_epoch");
    assert!(serde_json::from_value::<crate::memory::CopyBackingBinding>(wire).is_err());
    let mut wire=serde_json::to_value(copy_binding()).unwrap();wire["version"]=1.into();
    assert!(serde_json::from_value::<crate::memory::CopyBackingBinding>(wire).is_err());
}

#[test]
fn master_remote_slots_share_one_owner_with_local_backing_and_no_member_allocator() {
    let master=MemoryPools::new("master".into(),1).unwrap();
    let member=MemoryPools::new("member".into(),7).unwrap();
    let local=Location {endpoint:"master".into(),epoch:1,pool:"rank0".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
    let remote=Location {endpoint:"member".into(),epoch:7,pool:"rank1".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
    let binding=copy_binding();
    master.register_host(local.clone(),3,8).unwrap();
    member.register_copy_backing(remote.clone(),3,16,crate::memory::PhysicalPoolConfig::Host,binding.clone(),None).unwrap();
    master.register_remote_slots(remote.clone(),3,16,binding.clone()).unwrap();
    master.register_remote_slots(remote.clone(),3,16,binding).unwrap();
    master.bind_aligned_group(&[local.clone(),remote.clone()]).unwrap();
    let pages=master.allocate_aligned_group(&[(local.clone(),8,2),(remote.clone(),16,2)]).unwrap();
    assert_eq!(pages[0].iter().map(|p|p.slot).collect::<Vec<_>>(),pages[1].iter().map(|p|p.slot).collect::<Vec<_>>());
    assert_eq!(master.usage(&local).unwrap().available,1);
    assert_eq!(master.usage(&remote).unwrap().available,1);
    assert!(member.allocate_batch(&remote,16,1).is_err());
    assert!(member.capacity_events().ticket(&remote).is_none());
    assert!(master.map_pool(&remote).is_err());
    assert!(master.pin(&pages[1][0],Access::Read).is_err());
    assert!(master.prepare_host_write(&pages[1]).is_err());
    assert!(member.pin(&pages[1][0],Access::Write).is_err());
    let all=pages.into_iter().flatten().collect::<Vec<_>>();
    let mut retained=master.retain_allocations(&all,&[2,3]).unwrap();
    assert!(matches!(master.free_group(&all),Err(DataFlowError::Busy(_))));
    assert!(master.retire(&remote).is_err());
    let events=master.capacity_events();let local_ticket=events.ticket(&local).unwrap();let remote_ticket=events.ticket(&remote).unwrap();
    unsafe {retained.retire();} // Never exposed, no physical IO submitted.
    master.free_group(&all).unwrap();
    assert!(!local_ticket.unchanged());assert!(!remote_ticket.unchanged());
    assert_eq!(master.usage(&remote).unwrap().available,3);
    assert!(master.retain_allocations(&all,&[2]).is_err());
    master.retire(&remote).unwrap();master.retire(&local).unwrap();member.retire(&remote).unwrap();
}

#[test]
fn remote_slot_registration_is_bound_to_master_and_never_allocates_device_or_file_backing() {
    let master=MemoryPools::new("master".into(),1).unwrap();
    for storage in [StorageMedium::Device {device:u32::MAX},StorageMedium::File {volume:"unmounted".into()}] {
        let remote=Location {endpoint:"member".into(),epoch:9,pool:"remote".into(),storage};
        for fault in 0..4 {
            let mut binding=copy_binding();let mut location=remote.clone();
            match fault {0=>binding.master_endpoint="other".into(),1=>binding.master_epoch=2,
                2=>location.endpoint="master".into(),_=>location.epoch=0}
            assert!(master.register_remote_slots(location.clone(),2,8,binding).is_err());
            assert!(master.capacity_events().ticket(&location).is_none());
        }
        master.register_remote_slots(remote.clone(),2,8,copy_binding()).unwrap();
        let mut changed=copy_binding();changed.layout_id="changed".into();
        assert!(master.register_remote_slots(remote.clone(),2,8,changed).is_err());
        let pages=master.allocate_batch(&remote,8,2).unwrap();
        assert!(master.allocate_batch(&remote,8,1).is_err());
        assert!(master.prepare_device_write(&pages).is_err());
        assert!(master.map_pool(&remote).is_err());
        assert!(!master.remote_direct(&remote).unwrap());
        master.free_batch(&pages).unwrap();master.retire(&remote).unwrap();
        master.register_remote_slots(remote.clone(),2,8,copy_binding()).unwrap();
        let next=master.allocate_batch(&remote,8,2).unwrap();
        assert!(next.iter().all(|page|page.generation>pages[0].generation));
        assert!(master.free_batch(&pages).is_err());
        master.free_batch(&next).unwrap();master.retire(&remote).unwrap();
    }
}

#[test]
fn remote_aligned_slots_cannot_merge_distinct_management_layouts() {
    let pools=MemoryPools::new("master".into(),1).unwrap();
    let a=Location {endpoint:"member-a".into(),epoch:1,pool:"a".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
    let b=Location {endpoint:"member-b".into(),pool:"b".into(),..a.clone()};
    pools.register_remote_slots(a.clone(),2,8,copy_binding()).unwrap();
    let mut other=copy_binding();other.layout_id="other-dp".into();
    pools.register_remote_slots(b.clone(),2,8,other).unwrap();
    assert!(pools.bind_aligned_group(&[a.clone(),b.clone()]).is_err());
    assert!(pools.aligned_group_locations(&a).unwrap().is_empty());
    assert!(pools.aligned_group_locations(&b).unwrap().is_empty());
    let pages=pools.allocate_group(&[(a.clone(),8,1),(b.clone(),8,1)]).unwrap();
    pools.free_group(&pages.into_iter().flatten().collect::<Vec<_>>()).unwrap();
    pools.retire(&a).unwrap();pools.retire(&b).unwrap();
}

#[test]
fn copy_batch_to_packed_packs_file_sources_into_one_staging_slab() {
    let dir = tempfile::tempdir().unwrap();
    let transport = MemoryPools::new("local".into(), 1).unwrap();
    let file_loc = Location {
        endpoint: "local".into(),
        epoch: 1,
        pool: "ssd-src".into(),
        storage: StorageMedium::File { volume: "ssd".into() },
    };
    let host_loc = Location {
        endpoint: "local".into(),
        epoch: 1,
        pool: "cpu-tmp".into(),
        storage: StorageMedium::Host { numa: None, pinned: false },
    };
    let page_bytes = 512usize;
    let pages = 12usize;
    transport
        .register_file(file_loc.clone(), &dir.path().join("ssd_pages"), pages, page_bytes, FileDurability::Buffered)
        .unwrap();
    // Host staging pool has only 4 slots of 4096 bytes each (16 KiB total).
    // Unpacked staging of 12 pages would need 12 slots and fail with Capacity;
    // packed staging of 12 * 512B = 6 KiB needs only 2 contiguous slots (8 KiB).
    transport.register_host(host_loc.clone(), 4, 4096).unwrap();
    let sources: Vec<Allocation> = (0..pages)
        .map(|idx| {
            let alloc = transport.allocate_batch(&file_loc, page_bytes, 1).unwrap().pop().unwrap();
            let payload = vec![(idx as u8).wrapping_mul(17).wrapping_add(3); page_bytes];
            assert!(matches!(transport.write(&alloc, &payload), Completion::Complete));
            alloc
        })
        .collect();
    let slab_bytes = pages * page_bytes;
    let slab = transport.allocate_buffers(&host_loc, &[(slab_bytes, 256)]).unwrap().pop().unwrap();
    assert_eq!(transport.usage(&host_loc).unwrap().available, 2);
    let packed_copies: Vec<(Allocation, usize, usize)> = sources
        .iter()
        .enumerate()
        .map(|(idx, src)| (src.clone(), idx * page_bytes, page_bytes))
        .collect();
    let comp = omni_native_runtime::task::block_on(transport.copy_batch_to_packed_async(&slab, &packed_copies));
    assert!(matches!(comp, Completion::Complete));
    let actual = transport.read(&slab).unwrap();
    for idx in 0..pages {
        let expected = vec![(idx as u8).wrapping_mul(17).wrapping_add(3); page_bytes];
        assert_eq!(&actual[idx * page_bytes..(idx + 1) * page_bytes], expected.as_slice());
    }
    let overlap = vec![(sources[0].clone(), 0, 256), (sources[1].clone(), 128, 256)];
    let bad = omni_native_runtime::task::block_on(transport.copy_batch_to_packed_async(&slab, &overlap));
    assert!(matches!(bad, Completion::FailedSafe(_)));
}

#[test]
fn copy_batch_sliced_async_transfers_nonzero_source_and_target_offsets() {
    let transport = MemoryPools::default();
    let dir = tempfile::tempdir().unwrap();
    let host_loc = Location {
        endpoint: "local".into(),
        epoch: 1,
        pool: "host-sliced".into(),
        storage: StorageMedium::Host { numa: None, pinned: false },
    };
    let file_loc = Location {
        endpoint: "local".into(),
        epoch: 1,
        pool: "file-sliced".into(),
        storage: StorageMedium::File { volume: "nvme".into() },
    };
    transport.register_host(host_loc.clone(), 4, 64).unwrap();
    transport.register_temporary_file(file_loc.clone(), dir.path(), 4, 64, FileDurability::Buffered).unwrap();
    let src_host = transport.allocate_batch(&host_loc, 64, 1).unwrap().pop().unwrap();
    let dst_host = transport.allocate_batch(&host_loc, 64, 1).unwrap().pop().unwrap();
    let dst_file = transport.allocate_batch(&file_loc, 64, 1).unwrap().pop().unwrap();
    let src_payload: Vec<u8> = (0u8..64).collect();
    assert!(matches!(transport.write(&src_host, &src_payload), Completion::Complete));
    assert!(matches!(transport.write(&dst_host, &[0u8; 64]), Completion::Complete));
    assert!(matches!(transport.write(&dst_file, &[0u8; 64]), Completion::Complete));

    let comp = omni_native_runtime::task::block_on(transport.copy_batch_sliced_async(&[
        (src_host.clone(), 16, dst_host.clone(), 8, 24),
        (src_host.clone(), 32, dst_file.clone(), 4, 20),
    ]));
    assert!(matches!(comp, Completion::Complete));
    let got_host = transport.read(&dst_host).unwrap();
    assert_eq!(&got_host[..8], &[0u8; 8]);
    assert_eq!(&got_host[8..32], &src_payload[16..40]);
    assert_eq!(&got_host[32..], &[0u8; 32]);
    let got_file = transport.read(&dst_file).unwrap();
    assert_eq!(&got_file[..4], &[0u8; 4]);
    assert_eq!(&got_file[4..24], &src_payload[32..52]);
    assert_eq!(&got_file[24..], &[0u8; 40]);

    // Bounds overflow must fail safely.
    let bad = omni_native_runtime::task::block_on(transport.copy_batch_sliced_async(&[
        (src_host, 48, dst_host, 0, 24),
    ]));
    assert!(matches!(bad, Completion::FailedSafe(_)));
}
