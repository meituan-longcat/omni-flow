use super::*;
use std::{sync::atomic::{AtomicUsize,Ordering},task::Poll};
struct DeviceOwner {flushes:Arc<AtomicUsize>,drops:Arc<AtomicUsize>,fail:bool}
impl DeviceMemory for DeviceOwner {
    fn remote_write_visible(&self)->Result<()> {
        self.flushes.fetch_add(1,Ordering::SeqCst);
        if self.fail {Err(DataFlowError::Transfer("injected GPU visibility failure".into()))} else {Ok(())}
    }
}
impl Drop for DeviceOwner {fn drop(&mut self) {self.drops.fetch_add(1,Ordering::SeqCst);}}
fn owner(fail:bool)->(Arc<DeviceOwner>,Arc<AtomicUsize>,Arc<AtomicUsize>) {
    let flushes=Arc::new(AtomicUsize::new(0));let drops=Arc::new(AtomicUsize::new(0));
    (Arc::new(DeviceOwner {flushes:flushes.clone(),drops:drops.clone(),fail}),flushes,drops)
}
#[test]
fn explicit_unregister_checks_shared_views_and_retains_unknown_owner_without_retry() {
    let (engine,counters)=fault_engine(Fault::None);let (backing,_,drops)=owner(false);
    let mut device=unsafe {engine.register_device_owned(0xdead0000,8,0,backing).unwrap()};
    let alias=device.clone();assert!(matches!(device.retire(),Err(DataFlowError::Busy(_))));
    assert_eq!(counters.unregisters.load(Ordering::SeqCst),0);drop(alias);
    device.retire().unwrap();device.retire().unwrap();
    assert_eq!(counters.unregisters.load(Ordering::SeqCst),1);assert_eq!(drops.load(Ordering::SeqCst),1);
    drop(device);assert_eq!(counters.unregisters.load(Ordering::SeqCst),1);
    let (engine,counters)=fault_engine(Fault::Unregister);let (owner,_,drops)=owner(false);
    let mut device=unsafe {engine.register_device_owned(0xbeef0000,8,0,owner).unwrap()};
    assert!(matches!(device.retire(),Err(DataFlowError::Quarantined(_))));
    assert!(matches!(device.retire(),Err(DataFlowError::Quarantined(_))));
    drop(device);assert_eq!(counters.unregisters.load(Ordering::SeqCst),1);assert_eq!(drops.load(Ordering::SeqCst),0);
}
#[test]
fn device_pointer_never_enters_host_deref_or_memcpy() {
    let (engine,counters)=fault_engine(Fault::None);let (owner,_,drops)=owner(false);
    let device=unsafe {engine.register_device_owned(0xdead_0000,8,0,owner).unwrap()};
    let host=engine.allocate_host(8).unwrap();
    assert!(device.read().is_err());assert!(device.write(0,&[1]).is_err());
    assert!(device.read_into(0,&mut [0]).is_err());
    assert!(device.copy_local_to(&host).is_err());assert!(host.copy_local_to(&device).is_err());
    assert!(device.export_read().unwrap().is_device());
    assert!(device.slice(7,2).is_err());
    drop(device);assert_eq!(drops.load(Ordering::SeqCst),1);assert_eq!(counters.unregisters.load(Ordering::SeqCst),1);
}
#[test]
fn device_visibility_follows_nic_completion_before_releasing_owner() {
    let (engine,counters)=fault_engine(Fault::PendingOnce);let (owner,flushes,drops)=owner(false);
    let device=unsafe {engine.register_device_owned(0xdead_0000,8,0,owner).unwrap()};
    let mut read=unsafe {engine.submit_read(&device,"peer",&[ReadSpan {local_offset:0,remote_address:123,bytes:8}]).unwrap()};
    drop(device);assert!(read.poll().is_pending());assert_eq!(flushes.load(Ordering::SeqCst),0);
    assert_eq!(drops.load(Ordering::SeqCst),0);
    assert!(matches!(read.poll(),Poll::Ready(Completion::Complete)));
    assert_eq!(flushes.load(Ordering::SeqCst),1);assert_eq!(drops.load(Ordering::SeqCst),1);
    assert_eq!(counters.unregisters.load(Ordering::SeqCst),1);
}
#[test]
fn failed_device_visibility_quarantines_and_never_falls_back() {
    let (engine,counters)=fault_engine(Fault::None);let (owner,flushes,drops)=owner(true);
    let device=unsafe {engine.register_device_owned(0xdead_0000,8,0,owner).unwrap()};
    let mut read=unsafe {engine.submit_read(&device,"peer",&[ReadSpan {local_offset:0,remote_address:123,bytes:8}]).unwrap()};
    assert!(matches!(read.poll(),Poll::Ready(Completion::Unknown(_))));
    assert!(!engine.healthy());assert_eq!(flushes.load(Ordering::SeqCst),1);
    drop(read);drop(device);assert_eq!(drops.load(Ordering::SeqCst),0);
    assert_eq!(counters.submits.load(Ordering::SeqCst),1);
    assert_eq!(counters.unregisters.load(Ordering::SeqCst),0);
}
#[test]
fn device_registration_failure_retains_owner_and_forbids_retry() {
    let (engine,_)=fault_engine(Fault::Register);let (owner,_,drops)=owner(false);
    assert!(matches!(unsafe {engine.register_device_owned(0xdead_0000,8,0,owner)},Err(DataFlowError::Quarantined(_))));
    assert!(!engine.healthy());assert_eq!(drops.load(Ordering::SeqCst),0);
}
#[test]
fn tcp_rejects_device_registration_before_any_native_io() {
    let (mut engine,counters)=fault_engine(Fault::None);
    Arc::get_mut(&mut engine.inner).unwrap().protocol=Protocol::Tcp;
    let (owner,_,drops)=owner(false);
    assert!(unsafe {engine.register_device_owned(0xdead_0000,8,0,owner)}.is_err());
    assert!(engine.healthy());assert_eq!(drops.load(Ordering::SeqCst),1);
    assert_eq!(counters.submits.load(Ordering::SeqCst),0);assert_eq!(counters.unregisters.load(Ordering::SeqCst),0);
}
#[test]
fn tcp_receiver_rejects_device_descriptor_before_submit_and_releases_target_pins() {
    use crate::memory::{MemoryPools,Location,StorageMedium,RemoteDescriptor,RemoteSpan};
    let (mut engine,counters)=fault_engine(Fault::None);
    Arc::get_mut(&mut engine.inner).unwrap().protocol=Protocol::Tcp;
    let pools=MemoryPools::new("receiver".into(),1).unwrap();
    let location=Location {endpoint:"receiver".into(),epoch:1,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
    pools.register_registered_host(location.clone(),1,8,&engine).unwrap();
    let allocation=pools.allocate_batch(&location,8,1).unwrap();
    let listener=std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let channel=std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (_peer,_)=listener.accept().unwrap();
    let descriptor=RemoteDescriptor {endpoint:"peer".into(),device:true,spans:vec![RemoteSpan {address:0xdead0000,bytes:8,region:None}],digests:None};
    assert!(unsafe {pools.prepare_remote_read(&engine,&allocation,descriptor,channel)}.is_err());
    assert_eq!(counters.submits.load(Ordering::SeqCst),0);
    pools.free_batch(&allocation).unwrap();
    assert_eq!(pools.allocate_batch(&location,8,1).unwrap().len(),1);
}
#[test]
fn exported_device_owner_is_retained_on_unknown_not_returned_as_host_memory() {
    let (engine,counters)=fault_engine(Fault::None);let (owner,_,drops)=owner(false);
    let device=unsafe {engine.register_device_owned(0xdead_0000,8,0,owner).unwrap()};
    let exported=device.export_read().unwrap();drop(device);
    assert_eq!(drops.load(Ordering::SeqCst),0);
    exported.quarantine();
    assert_eq!(drops.load(Ordering::SeqCst),0);assert_eq!(counters.unregisters.load(Ordering::SeqCst),0);
}
#[test]
fn old_host_wire_defaults_never_authorize_device_export() {
    let request:crate::service::remote::RemoteRequest=serde_json::from_str(r#"{"namespace":"n","token":"secret","provider":"peer","epoch":1,"pages":[],"typed":null}"#).unwrap();
    assert!(!request.allow_device);
    assert!(!serde_json::to_value(request).unwrap().as_object().unwrap().contains_key("allow_device"));
    let descriptor:crate::memory::RemoteDescriptor=serde_json::from_str(r#"{"endpoint":"peer","spans":[]}"#).unwrap();
    assert!(!descriptor.device);
    assert!(!serde_json::to_value(descriptor).unwrap().as_object().unwrap().contains_key("device"));
}

#[test]
fn packed_remote_read_rejects_overlapping_or_out_of_bounds_slices_without_leaking_pins() {
    use crate::memory::{Location, MemoryPools, RemoteDescriptor, RemoteSpan, StorageMedium};
    let (engine, counters) = fault_engine(Fault::None);
    let pools = MemoryPools::new("receiver".into(), 1).unwrap();
    let loc = Location {
        endpoint: "receiver".into(),
        epoch: 1,
        pool: "stage".into(),
        storage: StorageMedium::Host { numa: None, pinned: false },
    };
    pools.register_registered_host(loc.clone(), 4, 256, &engine).unwrap();
    let slab = pools.allocate_buffers(&loc, &[(512, 256)]).unwrap().pop().unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let mk_chan = || {
        let c = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let _ = listener.accept().unwrap();
        c
    };
    let desc = RemoteDescriptor {
        endpoint: "peer".into(),
        device: false,
        spans: vec![
            RemoteSpan { address: 0x1000, bytes: 128, region: None },
            RemoteSpan { address: 0x2000, bytes: 128, region: None },
        ],
        digests: None,
    };
    assert!(unsafe {
        pools.prepare_remote_read_packed(&engine, &slab, &[(0, 128), (64, 128)], desc.clone(), mk_chan())
    }
    .is_err());
    assert!(unsafe {
        pools.prepare_remote_read_packed(&engine, &slab, &[(0, 128), (448, 128)], desc.clone(), mk_chan())
    }
    .is_err());
    let mut read = unsafe {
        pools.prepare_remote_read_packed(&engine, &slab, &[(0, 128), (256, 128)], desc, mk_chan())
    }
    .unwrap();
    read.cancel();
    drop(read);
    assert_eq!(counters.submits.load(Ordering::SeqCst), 0);
    pools.free_batch(&[slab]).unwrap();
    assert_eq!(pools.usage(&loc).unwrap().available, 4);
}
