//! Native reads retain real replica leases until the actual event drains.
use super::*;
use crate::memory::{DeviceRead,DeviceIpcDescriptor,ProducerOutcome};
use std::{os::unix::net::UnixStream,task::Poll};
pub(crate) struct RequestDeviceRead {
    native:NativeRead,scope:Arc<RequestScope>,leases:Vec<Arc<RequestReplicaLease>>,unknown:bool,
}
enum NativeRead { Device(DeviceRead), Host(crate::memory::HostRead) }
impl NativeRead {
    fn cancel(&mut self) {match self {Self::Device(r)=>r.cancel(),Self::Host(r)=>r.cancel()}}
    fn poll_with(&mut self,cx:&mut crate::memory::PollContext<'_>)->Poll<ProducerOutcome> {
        match self {Self::Device(r)=>r.poll_with(cx),Self::Host(r)=>r.poll_with(cx)}
    }
    fn requires_quarantine(&self)->bool {match self {
        Self::Device(r)=>r.requires_quarantine(),Self::Host(r)=>r.requires_quarantine(),
    }}
}
impl GlobalRequestRefs {
    pub(crate) fn prepare_device_read(&self,scope:&Arc<RequestScope>,items:&[PageRef])->Result<RequestDeviceRead> {
        self.prepare_read(scope,items,false)
    }
    pub(crate) fn prepare_native_read(&self,scope:&Arc<RequestScope>,items:&[PageRef])->Result<RequestDeviceRead> {
        self.prepare_read(scope,items,true)
    }
    fn prepare_read(&self,scope:&Arc<RequestScope>,items:&[PageRef],allow_host:bool)->Result<RequestDeviceRead> {
        Self::selection(items)?;
        let owner=self.owner(scope.owner())?;
        let prepared=self.prepare_reads(&owner,scope,items,None)?;
        let physical=(0..items.len()).map(|index|prepared.reader_at(index).expect("prepared reader").clone()).collect::<Vec<_>>();
        // Validate/pin native backing before installing request references.
        // Rejected host/invalid-device grants must not consume reference quota.
        let native=if allow_host && physical.iter().all(|lease|
            matches!(lease.allocation().location.storage,crate::memory::StorageMedium::Host {..})) {
            NativeRead::Host(ReplicaLease::prepare_host_read(&physical)?)
        } else {NativeRead::Device(ReplicaLease::prepare_device_read(&physical)?)};
        let mut prepared=prepared.into_install();
        let mut owner=owner.lock();Self::active(&owner,scope)?;
        let leases=self.install_reads(&mut owner,scope,&mut prepared)?;
        drop(owner);drop(prepared);
        Ok(RequestDeviceRead {native,scope:scope.clone(),leases,unknown:false})
    }
}
impl RequestDeviceRead {
    pub fn quarantine(&mut self) {self.unknown=true;}
    pub fn export(&mut self,channel:UnixStream)->Result<DeviceIpcDescriptor> {self.scope.check()?;match &mut self.native {
        NativeRead::Device(r)=>r.export_ipc(channel),
        NativeRead::Host(_)=>Err(DataFlowError::Invalid("Host reader requires Host attach".into())),
    }}
    pub fn export_host(&mut self,channel:UnixStream)->Result<crate::memory::HostIpcDescriptor> {
        self.scope.check()?;match &mut self.native {
            NativeRead::Host(r)=>r.export_ipc(channel),
            NativeRead::Device(_)=>Err(DataFlowError::Invalid("Device reader requires Device attach".into())),
        }
    }
    pub fn cancel(&mut self) {self.native.cancel();}
    pub fn poll(&mut self)->Poll<ProducerOutcome> {crate::memory::poll_unobserved(|cx|self.poll_with(cx))}
    pub(crate) fn poll_with(&mut self,cx:&mut crate::memory::PollContext<'_>)->Poll<ProducerOutcome> {
        if self.scope.check().is_err() {self.native.cancel();}
        let result=self.native.poll_with(cx);
        if matches!(result,Poll::Ready(ProducerOutcome::Unknown(_))) {self.unknown=true;}
        result
    }
}
impl Drop for RequestDeviceRead {
    fn drop(&mut self) {
        // Also cover teardown/unwind before the watcher observes a terminal
        // event. Native backing and metadata references must quarantine together.
        if self.unknown || self.native.requires_quarantine() {std::mem::forget(std::mem::take(&mut self.leases));}
    }
}
