//! Same-host CUDA IPC, coupled to one private owner channel per grant.
//! R means record was enqueued, NOT completion. D releases this grant's views;
//! a shared pool mapping closes only after its last safe grant reference.
//! MM queries its own event and requires both facts before returning pins.
use super::*;
use crate::memory::DeviceWriteView;
use serde::{Deserialize, Serialize};
use std::{io::Write, os::unix::net::UnixStream, task::Poll};
use super::ipc_mappings::{Mapping,Mappings};
use super::ipc_events::ImportedEvent;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::memory) struct IpcView {pub handle: Vec<u8>, pub offset: usize, pub bytes: usize}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceIpcDescriptor {
    #[serde(default, skip_serializing_if = "crate::memory::DeviceKind::is_default")]
    pub(crate) kind: crate::memory::DeviceKind,
    #[serde(default)] pub(crate) fence_protocol:u32,
    pub(crate) read_only:bool,
    pub(super) shared_event:bool,
    pub(super) uuid: [u8;16],
    pub(super) event: Vec<u8>,
    pub(super) views: Vec<IpcView>,
}

/// Native trusted adapter only. The channel must be the private peer paired by
/// MM with this exact grant. Do not expose this capability over public RPC.
/// Keeps imported addresses stable across producer-to-reader grant handoff.
/// This owns mappings only; callers must independently retain the MM tensor
/// lease and use a live grant for every access.
pub struct RetainedDeviceMappings { _mappings:Vec<Mapping> }
pub struct ImportedDeviceWrite {
    context: Arc<Context>, mappings: Vec<Mapping>, event: Option<ImportedEvent>, views: Vec<DeviceWriteView>,
    checkpoint: Option<super::event::ProducerEvent>, channel: UnixStream, exposed: bool, recorded: bool, closed: bool, failed: bool,
}
unsafe impl Send for ImportedDeviceWrite {}
fn handle(bytes: &[u8]) -> Result<abi::IpcHandle> {
    Ok(abi::IpcHandle {bytes: bytes.try_into().map_err(|_|DataFlowError::Invalid("CUDA IPC handle size".into()))?})
}
impl ImportedDeviceWrite {
    pub fn device_kind(&self) -> crate::memory::DeviceKind {
        self.context.device_kind()
    }
    pub fn retain_mappings(&self)->Result<RetainedDeviceMappings> {
        if self.closed || self.failed {return Err(DataFlowError::Stale("closed IPC grant".into()));}
        Ok(RetainedDeviceMappings {_mappings:self.mappings.iter().map(Mapping::retain).collect::<Result<_>>()?})
    }
    /// # Safety
    /// Descriptor/channel originate from the same live trusted MM grant. MM
    /// retains exports until this object drains/closes; no fork/clone/replay.
    pub unsafe fn open(descriptor: DeviceIpcDescriptor, ordinal: u32, channel: UnixStream) -> Result<Self> {
        if descriptor.read_only {return Err(DataFlowError::Invalid("reader grant cannot become a writer".into()));}
        let kind = descriptor.kind;
        Self::open_with(descriptor,Context::shared_for_kind(kind,ordinal)?,channel,Mappings::shared())
    }
    unsafe fn open_with(descriptor:DeviceIpcDescriptor,context:Arc<Context>,channel:UnixStream,registry:Arc<Mappings>)->Result<Self> {
        if descriptor.fence_protocol>1 || (descriptor.fence_protocol==1 && (!descriptor.views.is_empty() || descriptor.read_only)) || (descriptor.fence_protocol==0 && descriptor.views.is_empty()) || descriptor.views.len()>256 {return Err(DataFlowError::Invalid("IPC view coverage".into()));}
        handle(&descriptor.event)?;
        for view in &descriptor.views {
            handle(&view.handle)?;
            if view.bytes==0 || view.offset.checked_add(view.bytes).is_none() {return Err(DataFlowError::Invalid("IPC view range".into()));}
        }
        let ordinal=context.ordinal;
        let mut result = Self {context, mappings: Vec::new(), event: None, views: Vec::new(),
            checkpoint:None, channel, exposed: false, recorded: false, closed: false, failed: false};
        {
            let uuid_bytes = result.context.device_uuid()?;
            if uuid_bytes!=descriptor.uuid {return Err(DataFlowError::Invalid(format!("IPC physical device mismatch: consumer ordinal={ordinal}, consumer UUID={:02x?}, exported UUID={:02x?}",uuid_bytes,descriptor.uuid)));}
            if !descriptor.views.is_empty() {
                let _current = result.context.enter()?;
                let mut opened = std::collections::HashMap::new();
                for view in descriptor.views {
                    let base = if let Some(base) = opened.get(&view.handle) {*base} else {
                        let mapping=registry.acquire(result.context.clone(),uuid_bytes,handle(&view.handle)?)?;
                        let base=mapping.base;
                        result.mappings.push(mapping); opened.insert(view.handle, base); base
                    };
                    let address = base.checked_add(view.offset as u64).ok_or_else(||DataFlowError::Invalid("IPC address overflow".into()))?;
                    result.views.push(DeviceWriteView {address, bytes: view.bytes, device: ordinal});
                }
            }
            result.event=Some(ImportedEvent::open(result.context.clone(),handle(&descriptor.event)?,descriptor.shared_event)?);
        }
        Ok(result)
    }
    /// Pure geometry observation. Unlike views(), this does not expose the
    /// mapping or change record/checkpoint state and authorizes no device use.
    pub fn view_bounds(&self,index:usize)->Result<(u64,usize)> {
        if self.recorded||self.closed {return Err(DataFlowError::Stale("closed IPC producer".into()));}
        self.views.get(index).map(|view|(view.address,view.bytes))
            .ok_or_else(||DataFlowError::Invalid("native grant view index out of range".into()))
    }
    /// # Safety
    /// Enqueue all accesses on this physical device, then record exactly once.
    /// Pointers must never escape this object's producer lifetime.
    pub unsafe fn views(&mut self) -> Result<&[DeviceWriteView]> {
        if self.recorded || self.closed {return Err(DataFlowError::Stale("closed IPC producer".into()));}
        self.exposed = true; Ok(&self.views)
    }
    /// # Safety
    /// Explicit live stream must cover every access, including subsidiary streams.
    pub unsafe fn record_completion(&mut self, stream: Handle) -> Result<()> {
        if !self.exposed || self.recorded || self.closed || self.failed {return Err(DataFlowError::Invalid("IPC producer record order".into()));}
        if let Some(event)=self.checkpoint.as_mut().filter(|event|event.was_recorded()) {match event.poll() {
            Poll::Pending=>return Err(DataFlowError::Busy("checkpoint must drain before terminal record".into())),
            Poll::Ready(Err(error))=>{self.failed=true;return Err(error);},Poll::Ready(Ok(()))=>(),
        }}
        let _current = self.context.enter()?;
        let mut context = std::ptr::null_mut();
        // Null is CUDA's default stream on the primary context entered above.
        // Explicit streams must still be proved to belong to that context.
        if !stream.is_null() {
            check((self.context.api.stream_context)(stream, &mut context), "IPC stream context")?;
            if context!=self.context.handle {return Err(DataFlowError::Invalid("foreign IPC stream".into()));}
        }
        self.recorded = true;
        self.failed = true;
        self.event.as_ref().unwrap().record(stream)?;
        self.channel.write_all(b"R")?;
        self.failed = false; Ok(())
    }
    /// Prepare the reusable local event outside the iterative compute loop.
    pub fn prepare_checkpoints(&mut self)->Result<()> {
        if self.recorded || self.closed || self.failed {return Err(DataFlowError::Stale("closed IPC grant".into()));}
        if self.checkpoint.is_none() {self.checkpoint=Some(super::event::ProducerEvent::new(self.context.clone())?);}
        Ok(())
    }
    /// Order another use of this retained grant without publishing, closing,
    /// contacting MM, or changing its original allocation authority.
    /// # Safety
    /// Called on the submitting thread; stream joins every preceding access.
    /// Conflicting participants may run only after poll_checkpoint completes.
    pub unsafe fn record_checkpoint(&mut self,stream:Handle)->Result<()> {
        if !self.exposed || self.recorded || self.closed || self.failed {
            return Err(DataFlowError::Stale("checkpoint requires a live exposed grant".into()));
        }
        let event=self.checkpoint.as_mut().ok_or_else(||DataFlowError::Invalid("checkpoint event must be prepared outside compute".into()))?;event.rearm_local()?;
        if let Err(error)=event.record(stream) {self.failed=true;return Err(error);}
        Ok(())
    }
    pub fn poll_checkpoint(&mut self)->Poll<Result<()>> {
        if self.failed {return Poll::Ready(Err(DataFlowError::Quarantined("IPC checkpoint failure is sticky".into())));}
        let Some(event)=self.checkpoint.as_mut() else {return Poll::Ready(Err(DataFlowError::Invalid("checkpoint was not recorded".into())));};
        let result=event.poll();if matches!(result,Poll::Ready(Err(_))) {self.failed=true;}result
    }
    /// Nonblocking actual GPU fence. Release this grant's mappings before notifying MM; there
    /// is no timeout-based reuse and a dropped channel never proves completion.
    pub fn poll(&mut self) -> Poll<Result<()>> {
        if self.failed {return Poll::Ready(Err(DataFlowError::Quarantined("IPC producer failure is sticky".into())));}
        if self.closed {return Poll::Ready(Ok(()));}
        if !self.recorded {return Poll::Pending;}
        let queried = self.event.as_ref().unwrap().query();
        match queried {
            Ok(600) => Poll::Pending,
            Ok(0) if self.context.healthy.load(Ordering::Acquire) => {
                let result = self.close().and_then(|_|self.channel.write_all(b"D").map_err(Into::into));
                if result.is_err() {self.failed=true;}
                Poll::Ready(result)
            }
            Ok(code) => {self.failed=true;Poll::Ready(Err(DataFlowError::Quarantined(format!("IPC event query {code}"))))},
            Err(error) => {self.failed=true;Poll::Ready(Err(error))},
        }
    }
    fn close(&mut self) -> Result<()> {
        let current = self.context.enter()?;
        while let Some(mapping) = self.mappings.last_mut() {
            mapping.release()?; self.mappings.pop();
        }
        if let Some(event)=&mut self.event {event.release()?;}
        self.event=None;
        drop(current);
        if !self.context.healthy.load(Ordering::Acquire) {return Err(DataFlowError::Quarantined("IPC close context restore".into()));}
        self.closed = true; Ok(())
    }
}

/// Read-only adapter using the same pool mapping references and event channel.
/// The CUDA pointer is not hardware write-protected; trusted native callers
/// must obey the read-only contract, just as they obey bounds/stream lifetimes.
pub struct ImportedDeviceRead {inner:ImportedDeviceWrite,views:Vec<crate::memory::DeviceReadView>}
impl ImportedDeviceRead {
    pub fn device_kind(&self) -> crate::memory::DeviceKind {
        self.inner.device_kind()
    }
    pub fn retain_mappings(&self)->Result<RetainedDeviceMappings> {self.inner.retain_mappings()}
    /// # Safety
    /// Trusted MM grant/channel; never fork/replay or write through its views.
    pub unsafe fn open(descriptor:DeviceIpcDescriptor,ordinal:u32,channel:UnixStream)->Result<Self> {
        if !descriptor.read_only {return Err(DataFlowError::Invalid("writer grant is not a reader lease".into()));}
        let kind = descriptor.kind;
        let inner=ImportedDeviceWrite::open_with(descriptor,Context::shared_for_kind(kind,ordinal)?,channel,Mappings::shared())?;
        let views=inner.views.iter().map(|v|crate::memory::DeviceReadView {address:v.address,bytes:v.bytes,device:v.device}).collect();
        Ok(Self {inner,views})
    }
    /// Same read-only geometry projection as the original imported mapping.
    pub fn view_bounds(&self,index:usize)->Result<(u64,usize)> {self.inner.view_bounds(index)}
    /// # Safety
    /// Read only, on the explicit stream later recorded; no escaped pointers.
    pub unsafe fn views(&mut self)->Result<&[crate::memory::DeviceReadView]> {self.inner.views()?;Ok(&self.views)}
    /// # Safety
    /// Stream joins every read before recording; no accesses may follow.
    pub unsafe fn record_completion(&mut self,stream:Handle)->Result<()> {self.inner.record_completion(stream)}
    pub fn poll(&mut self)->Poll<Result<()>> {self.inner.poll()}
}

#[cfg(test)]
#[path="ipc_tests.rs"]
mod tests;
impl Drop for ImportedDeviceWrite {
    fn drop(&mut self) {
        if self.closed {return;}
        if self.exposed || self.close().is_err() {
            for mapping in &mut self.mappings {mapping.quarantine();}
            if let Some(event)=&mut self.event {event.quarantine();}
            std::mem::forget(self.context.clone());
        }
        // Channel EOF informs MM to quarantine. No fabricated D on abandon.
    }
}
