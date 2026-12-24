//! Native producer access to an entire batch of pinned Device slots. This is
//! physical completion, NOT a Ready provider, immutable page or manifest receipt.
use super::{Completion, io::IoGuard, pool::StoragePin, backends::device::ProducerEvent};
use crate::types::{DataFlowError, Result};
use std::{ffi::c_void, task::Poll, os::unix::net::UnixStream};

#[derive(Clone, Copy, Debug)]
pub struct DeviceWriteView { pub address: u64, pub bytes: usize, pub device: u32 }
/// Trusted native adapter only: address may only be read, never written.
#[derive(Clone,Copy,Debug)]
pub struct DeviceReadView {pub address:u64,pub bytes:usize,pub device:u32}
pub struct DeviceRead {inner:DeviceWrite}
impl DeviceRead {
    pub(crate) fn merge_prepared(mut readers:Vec<Self>)->Result<Self> {
        if readers.is_empty() || readers.iter().any(|r|r.inner.prepared.is_none()) {return Err(DataFlowError::Invalid("reader merge requires unexposed grants".into()));}
        let device=readers[0].inner.views.first().map(|v|v.device);
        if readers.iter().flat_map(|r|&r.inner.views).any(|v|Some(v.device)!=device) {return Err(DataFlowError::Invalid("reader merge requires one CUDA device".into()));}
        let event=readers[0].inner.event.independent()?;let mut pins=vec![];let mut views=vec![];
        for reader in &mut readers {pins.extend(reader.inner.prepared.take().unwrap());views.extend_from_slice(&reader.inner.views);}
        Ok(Self::new(DeviceWrite::new(pins,event,views)))
    }

    pub(crate) fn new(inner:DeviceWrite)->Self {Self {inner}}
    pub fn export_ipc(&mut self,channel:UnixStream)->Result<super::DeviceIpcDescriptor> {
        let mut descriptor=self.inner.export_ipc(channel)?;descriptor.read_only=true;Ok(descriptor)
    }
    pub fn cancel(&mut self) {self.inner.cancel();}
    pub fn poll(&mut self)->Poll<ProducerOutcome> {crate::memory::poll_unobserved(|cx|self.poll_with(cx))}
    pub(crate) fn poll_with(&mut self,cx:&mut crate::memory::PollContext<'_>)->Poll<ProducerOutcome> {self.inner.poll_with(cx)}
    pub(crate) fn requires_quarantine(&self)->bool {
        self.inner.active.is_some() || matches!(self.inner.outcome,Some(ProducerOutcome::Unknown(_)))
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProducerOutcome { Complete, Cancelled, Unknown(String) }

#[must_use = "record all producer work then poll the event; cancel alone is not a fence"]
pub struct DeviceWrite {
    prepared: Option<Vec<StoragePin>>, active: Option<IoGuard>, event: ProducerEvent,
    views: Vec<DeviceWriteView>, recorded: bool, cancelled: bool, outcome: Option<ProducerOutcome>,
    remote: Option<omni_native_runtime::io::unix::CompletionRead>,
    retain_complete: bool,
}
impl DeviceWrite {
    /// Declare another participant before exposing any address. Participants
    /// share one original exclusive pin group but have independent real fences.
    pub(crate) fn completed_read(&self,index:usize)->Result<super::CompletedRead> {
        if self.cancelled {return Err(DataFlowError::Cancelled);}
        let pins=self.prepared.as_deref().or_else(||self.active.as_ref().map(IoGuard::pins))
            .ok_or_else(||DataFlowError::Stale("producer pins already released".into()))?;
        let pin=pins.get(index).ok_or_else(||DataFlowError::Invalid("completed tensor index".into()))?;
        super::CompletedRead::device(pin,&self.event,self.views[index])
    }
    pub(crate) fn joined_participant(&self)->Result<Self> {
        if self.cancelled || self.outcome.is_some() || self.recorded || self.remote.is_some() {
            return Err(DataFlowError::Invalid("producer participant declaration after exposure".into()));
        }
        let pins=self.prepared.as_ref().ok_or_else(||DataFlowError::Invalid("producer already exposed".into()))?;
        Ok(Self::new(pins.iter().map(StoragePin::retain_for_joined_producer).collect(),
            self.event.independent()?,self.views.clone()))
    }
    pub(super) fn new(pins: Vec<StoragePin>, event: ProducerEvent, views: Vec<DeviceWriteView>) -> Self {
        Self { prepared: Some(pins), active: None, event, views, recorded: false, cancelled: false, outcome: None, remote: None, retain_complete: false }
    }
    pub(crate) fn share_completion_event(&mut self,other:&Self)->Result<bool> {
        if self.prepared.is_none() || other.prepared.is_none() {return Err(DataFlowError::Invalid("producer already exposed".into()));}
        self.event.share(&other.event)
    }
    pub(crate) fn mark_completion_event_shared(&self)->Result<()> {
        if self.prepared.is_none() {return Err(DataFlowError::Invalid("producer already exposed".into()));}
        self.event.mark_shared()
    }
    pub(crate) fn retain_completed_pins(&mut self) {self.retain_complete = true;}
    pub(crate) fn release_completed_pins(&mut self) {
        if matches!(self.outcome, Some(ProducerOutcome::Complete|ProducerOutcome::Cancelled)) {
            if let Some(active)=self.active.take() {active.finish(Completion::Complete);}
        }
    }
    /// Bind an exact grant to a private same-host native producer channel.
    /// The peer receives this descriptor out-of-band; ordinary RPC flags cannot
    /// record a fence or release a mapping. No raw virtual address is serialized.
    pub fn export_ipc(&mut self, channel: UnixStream) -> Result<super::DeviceIpcDescriptor> {
        if self.cancelled || self.outcome.is_some() {return Err(DataFlowError::Cancelled);}
        let pins = self.prepared.as_ref().ok_or_else(||DataFlowError::Invalid("producer already exposed".into()))?;
        let views = pins.iter().map(StoragePin::ipc_view).collect::<Result<Vec<_>>>()?;
        self.event.bind_peer(&channel)?;
        let descriptor = self.event.export(views)?;
        let channel=omni_native_runtime::io::unix::CompletionRead::new(channel,b"RD")?;
        self.active = Some(IoGuard::new(self.prepared.take().unwrap()));
        self.event.remote_exposed();
        self.remote = Some(channel);
        Ok(descriptor)
    }
    /// # Safety
    /// Trusted in-process adapter only. Enqueue writes only within these views,
    /// on this device's primary context, then record the stream covering ALL
    /// accesses. Never use/save the addresses after record_completion or Drop.
    /// Scope cancellation forbids new work but does not stop already queued DMA.
    pub unsafe fn views(&mut self) -> Result<&[DeviceWriteView]> {
        if self.remote.is_some() {return Err(DataFlowError::Invalid("IPC producer cannot expose local pointers".into()));}
        if self.cancelled || self.outcome.is_some() { return Err(DataFlowError::Cancelled); }
        if self.recorded { return Err(DataFlowError::Invalid("producer already recorded".into())); }
        if let Some(pins) = self.prepared.take() { self.active = Some(IoGuard::new(pins)); }
        Ok(&self.views)
    }
    /// # Safety
    /// `stream` must be live on the views' device/context and must capture every
    /// prior access to the exposed pointers (join any subsidiary streams first).
    /// Exactly one record, even after cancel; no new writes may follow it.
    pub unsafe fn record_completion(&mut self, stream: *mut c_void) -> Result<()> {
        if self.remote.is_some() {return Err(DataFlowError::Invalid("IPC producer records through its private channel".into()));}
        if self.active.is_none() || self.recorded || self.outcome.is_some() {
            return Err(DataFlowError::Invalid("producer must expose views and record exactly once".into()));
        }
        self.recorded = true;
        if let Err(error) = self.event.record(stream) {
            let reason = error.to_string(); self.finish(ProducerOutcome::Unknown(reason.clone()));
            return Err(DataFlowError::Quarantined(reason));
        }
        Ok(())
    }
    pub fn cancel(&mut self) {
        self.cancelled = true;
        if self.prepared.take().is_some() { self.outcome = Some(ProducerOutcome::Cancelled); }
    }
    /// Nonblocking, no deadline and no implicit driver/stream synchronization.
    pub fn poll(&mut self) -> Poll<ProducerOutcome> {crate::memory::poll_unobserved(|cx|self.poll_with(cx))}
    pub(crate) fn poll_with(&mut self,cx:&mut crate::memory::PollContext<'_>)->Poll<ProducerOutcome> {
        if let Some(outcome) = &self.outcome {
            return Poll::Ready(if self.cancelled && *outcome == ProducerOutcome::Complete {
                ProducerOutcome::Cancelled
            } else { outcome.clone() });
        }
        if !self.recorded {
            if let Some(channel)=&mut self.remote {
                match cx.future(channel) {
                    Poll::Pending=>return Poll::Pending,
                    Poll::Ready(Ok(()))=>{self.recorded=true;self.event.remote_recorded();}
                    Poll::Ready(Err(_))=>{
                        let outcome=ProducerOutcome::Unknown("IPC producer disconnected or invalid record/close sequence".into());
                        self.finish(outcome.clone());return Poll::Ready(outcome);
                    }
                }
            }
        }
        // remote_exposed keeps the event and pins uncertain throughout the
        // async R/D wait. Only a complete close sequence permits CUDA query.
        if !self.recorded { return Poll::Pending; }
        match self.event.poll() {
            Poll::Pending => cx.sample(Poll::Pending),
            Poll::Ready(result) => {
                let outcome = match result {
                    Ok(()) if self.cancelled => ProducerOutcome::Cancelled,
                    Ok(()) => ProducerOutcome::Complete,
                    Err(error) => ProducerOutcome::Unknown(error.to_string()),
                };
                self.finish(outcome.clone()); Poll::Ready(outcome)
            }
        }
    }
    fn finish(&mut self, outcome: ProducerOutcome) {
        let completion = match &outcome {
            ProducerOutcome::Unknown(reason) => Completion::Unknown(reason.clone()),
            _ => Completion::Complete,
        };
        if !self.retain_complete || outcome != ProducerOutcome::Complete {
            self.active.take().unwrap().finish(completion);
        }
        self.outcome = Some(outcome);
    }
}
impl Drop for DeviceWrite {fn drop(&mut self) {self.release_completed_pins();}}
// Field drop releases unexposed pins safely; an armed IoGuard quarantines on
// abandonment/unwind. Owner cancellation must not disarm it or invent a fence.
