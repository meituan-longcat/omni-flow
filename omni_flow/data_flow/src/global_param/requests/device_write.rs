//! Producer lifetime belongs to the existing request's private reservation.
//! Cancellation revokes new access, but never releases an active CUDA write.
use super::*;
use crate::memory::{DeviceWrite, DeviceWriteView, ProducerOutcome};
use std::{ffi::c_void, task::Poll};

#[must_use = "drain the actual producer event even after request cancellation"]
pub struct RequestDeviceWrite {
    // Drop order is important: native pins drain/quarantine before attempting
    // private free, so an abandoned write cannot return its quota or backing.
    pub(super) native: NativeWrite,
    pub(super) retention:Vec<crate::memory::AllocationRetention>,
    pub(super) reservation: crate::global_param::request_refs::AllocationBorrow<PreparedAllocation>,
    pub(super) held:Vec<crate::global_param::request_refs::AllocationBorrow<PreparedAllocation>>}
pub(super) enum NativeWrite {Device(DeviceWrite),Host(crate::memory::HostWrite)}
impl NativeWrite {
    pub(super) fn retain_completed_pins(&mut self) {match self {Self::Device(w)=>w.retain_completed_pins(),Self::Host(w)=>w.retain_completed_pins()}}
    pub(super) fn release_completed_pins(&mut self) {match self {Self::Device(w)=>w.release_completed_pins(),Self::Host(w)=>w.release_completed_pins()}}
    fn cancel(&mut self) {match self {Self::Device(w)=>w.cancel(),Self::Host(w)=>w.cancel()}}
    fn poll_with(&mut self,cx:&mut crate::memory::PollContext<'_>)->Poll<ProducerOutcome> {match self {Self::Device(w)=>w.poll_with(cx),Self::Host(w)=>w.poll_with(cx)}}
}
impl crate::global_param::request_refs::AllocationBorrow<PreparedAllocation> {
    pub fn prepare_device_write(&self, indices: &[usize]) -> Result<RequestDeviceWrite> {
        self.scope.check()?;
        let native = self.writes.prepare_device_write(self.range.clone(), indices)?;
        self.scope.check()?;
        Ok(RequestDeviceWrite { native:NativeWrite::Device(native), retention:vec![], reservation: self.clone(),held:vec![] })
    }
    pub(super) fn prepare_native_write(&self,indices:&[usize])->Result<RequestDeviceWrite> {
        if matches!(self.target.location.storage,crate::memory::StorageMedium::Host {..}) {
            self.scope.check()?;
            let native=self.writes.prepare_host_write(self.range.clone(),indices)?;
            self.scope.check()?;
            Ok(RequestDeviceWrite {native:NativeWrite::Host(native),retention:vec![],reservation:self.clone(),held:vec![]})
        } else {self.prepare_device_write(indices)}
    }
    pub(super) fn prepare_request_fence(&self,indices:&[usize])->Result<RequestDeviceWrite> {
        self.scope.check()?;
        // Every exported completion channel owns its selected slot references.
        // Parent cancellation cannot prove a publication child's IO completed.
        let retention=vec![self.writes.retain_request_range(self.range.clone(),indices)?];
        let native=if matches!(self.target.location.storage,crate::memory::StorageMedium::Host {..}) {
            NativeWrite::Host(crate::memory::HostWrite::completion_fence())
        } else {NativeWrite::Device(self.writes.prepare_request_device_fence(&self.target.location)?)};
        Ok(RequestDeviceWrite {native,retention,reservation:self.clone(),held:vec![]})
    }
    pub(super) fn retain_request_fence_range(&self,indices:&[usize])->Result<crate::memory::AllocationRetention> {
        self.scope.check()?;
        self.writes.retain_request_range(self.range.clone(),indices)
    }
    pub(super) fn prepare_empty_fence(&self) -> Result<RequestDeviceWrite> {
        self.scope.check()?;
        let native = if matches!(self.target.location.storage, crate::memory::StorageMedium::Host { .. }) {
            NativeWrite::Host(crate::memory::HostWrite::completion_fence())
        } else {
            NativeWrite::Device(self.writes.prepare_request_device_fence(&self.target.location)?)
        };
        Ok(RequestDeviceWrite { native, retention: Vec::new(), reservation: self.clone(), held: Vec::new() })
    }

}
impl RequestDeviceWrite {
    fn expose_retention(&mut self)->Result<()> {
        for retention in &mut self.retention {retention.expose()?;}
        Ok(())
    }

    pub fn export_ipc(&mut self, channel: std::os::unix::net::UnixStream) -> Result<crate::memory::DeviceIpcDescriptor> {
        self.reservation.scope.check()?;
        self.expose_retention()?;
        match &mut self.native {NativeWrite::Device(w)=>w.export_ipc(channel),NativeWrite::Host(_)=>Err(DataFlowError::Invalid("Host producer requires Host attach".into()))}
    }
    pub(super) fn export_host(&mut self,channel:std::os::unix::net::UnixStream)->Result<crate::memory::HostIpcDescriptor> {
        self.reservation.scope.check()?;
        self.expose_retention()?;
        match &mut self.native {NativeWrite::Host(w)=>w.export_ipc(channel),NativeWrite::Device(_)=>Err(DataFlowError::Invalid("Device producer requires Device attach".into()))}
    }
    /// # Safety
    /// Same contract as DeviceWrite::views: native adapter only, no pointer use
    /// after recording completion or dropping this handle. Never serialize it.
    pub unsafe fn views(&mut self) -> Result<&[DeviceWriteView]> {
        self.reservation.scope.check()?;
        self.expose_retention()?;
        match &mut self.native {NativeWrite::Device(w)=>w.views(),NativeWrite::Host(_)=>Err(DataFlowError::Invalid("Host producer has no Device views".into()))}
    }
    /// # Safety
    /// Stream must capture all accesses on this reservation's device/context.
    /// This call remains necessary/legal after cancel/EOF to establish a fence.
    pub unsafe fn record_completion(&mut self, stream: *mut c_void) -> Result<()> {
        if self.reservation.scope.check().is_err() { self.native.cancel(); }
        match &mut self.native {NativeWrite::Device(w)=>w.record_completion(stream),NativeWrite::Host(_)=>Err(DataFlowError::Invalid("Host producer requires CPU close".into()))}
    }
    pub fn cancel(&mut self) { self.native.cancel(); }
    pub fn poll(&mut self) -> Poll<ProducerOutcome> {crate::memory::poll_unobserved(|cx|self.poll_with(cx))}
    pub(crate) fn poll_with(&mut self,cx:&mut crate::memory::PollContext<'_>)->Poll<ProducerOutcome> {
        if self.reservation.scope.check().is_err() { self.native.cancel(); }
        let outcome = self.native.poll_with(cx);
        if matches!(outcome,Poll::Ready(ProducerOutcome::Complete|ProducerOutcome::Cancelled)) {
            for retention in &mut self.retention {
                // Native Host close / CUDA event + mapping close, not scope
                // cancellation, established the terminal physical boundary.
                unsafe {retention.retire();}
            }
            self.retention.clear();
        }
        if self.reservation.scope.check().is_err() {
            self.native.cancel();
            if outcome == Poll::Ready(ProducerOutcome::Complete) { return Poll::Ready(ProducerOutcome::Cancelled); }
        }
        outcome
    }
}
