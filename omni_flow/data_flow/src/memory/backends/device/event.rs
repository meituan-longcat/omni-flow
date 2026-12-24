//! Completion events shared only by components of one rank/device operation.
//! Every member still owns its pins, record/close channel and completion proof.
use super::*;
use parking_lot::Mutex;
use std::{os::{fd::AsRawFd,unix::net::UnixStream},task::Poll};

struct State {
    shared: bool,
    stream: Option<usize>,
    peer: Option<i32>,
    local: bool,
    unknown: bool,
    completed: bool,
    handle: Handle,
    exported: Option<abi::IpcHandle>,
}
struct Event { context:Arc<Context>, state:Mutex<State> }
unsafe impl Send for Event {}
unsafe impl Sync for Event {}
pub(in crate::memory) struct ProducerEvent { inner:Arc<Event>, recorded:bool, pending:bool }
impl ProducerEvent {
    pub(super) fn was_recorded(&self)->bool {self.recorded}
    pub(super) fn rearm_local(&mut self)->Result<()> {
        let mut state=self.inner.state.lock();
        if self.pending || state.shared || state.peer.is_some() || state.unknown {
            return Err(DataFlowError::Busy("local checkpoint has not safely drained".into()));
        }
        self.recorded=false;state.stream=None;state.local=false;state.completed=false;Ok(())
    }
    pub fn independent(&self)->Result<Self> {Self::new(self.inner.context.clone())}
    pub(super) fn new(context:Arc<Context>)->Result<Self> {
        let handle=context.take_local_event()?;
        let inner=Arc::new(Event {
            context,
            state:Mutex::new(State {
                shared:false,
                stream:None,
                peer:None,
                local:false,
                unknown:false,
                completed:false,
                handle,
                exported:None,
            }),
        });
        if !inner.context.healthy.load(Ordering::Acquire) {return Err(DataFlowError::Quarantined("CUDA event context restore".into()));}
        Ok(Self {inner,recorded:false,pending:false})
    }
    /// Only unexposed writes of the same rank may join. Physical context and
    /// device must match; a later attach also checks the actual Unix peer PID.
    pub fn share(&mut self,other:&Self)->Result<bool> {
        if self.recorded || self.pending || other.recorded || other.pending {
            return Err(DataFlowError::Invalid("completion event already exposed".into()));
        }
        let a=&self.inner.context;let b=&other.inner.context;
        if a.ordinal!=b.ordinal || a.handle!=b.handle {return Ok(false);}
        other.inner.state.lock().shared=true;
        self.inner=other.inner.clone();Ok(true)
    }
    pub fn mark_shared(&self)->Result<()> {
        if self.recorded || self.pending {
            return Err(DataFlowError::Invalid("completion event already exposed".into()));
        }
        self.inner.state.lock().shared=true;
        Ok(())
    }
    pub fn bind_peer(&self,channel:&UnixStream)->Result<()> {
        let mut state=self.inner.state.lock();
        if !state.shared {return Ok(());}
        let mut credentials:libc::ucred=unsafe {std::mem::zeroed()};
        let mut length=std::mem::size_of::<libc::ucred>() as libc::socklen_t;
        let code=unsafe {libc::getsockopt(channel.as_raw_fd(),libc::SOL_SOCKET,libc::SO_PEERCRED,
            (&mut credentials as *mut libc::ucred).cast(),&mut length)};
        if code!=0 {return Err(std::io::Error::last_os_error().into());}
        if state.local || state.peer.is_some_and(|pid|pid!=credentials.pid) {
            return Err(DataFlowError::Invalid("shared completion event requires one producer process".into()));
        }
        state.peer=Some(credentials.pid);Ok(())
    }
    /// All member accesses must be joined onto the same explicit stream.
    pub unsafe fn record(&mut self,stream:Handle)->Result<()> {
        if self.recorded {return Err(DataFlowError::Invalid("producer event already recorded".into()));}
        let mut state=self.inner.state.lock();let context=&self.inner.context;
        let _current=context.enter()?;
        let mut actual=std::ptr::null_mut();
        if !stream.is_null() {
            check((context.api.stream_context)(stream,&mut actual),"producer stream context")?;
            if actual!=context.handle {return Err(DataFlowError::Invalid("foreign producer stream context".into()));}
        }
        if state.peer.is_some() || state.stream.is_some_and(|prior|prior!=stream as usize) {
            return Err(DataFlowError::Invalid("shared producer event requires one joined stream".into()));
        }
        state.stream=Some(stream as usize);state.local=true;
        self.recorded=true;self.pending=true;
        check((context.api.event_record)(state.handle,stream),"producer event record")
    }
    pub fn poll(&mut self)->Poll<Result<()>> {
        if !self.recorded {return Poll::Pending;}
        if !self.pending {return Poll::Ready(Ok(()));}
        let mut state=self.inner.state.lock();let context=&self.inner.context;
        let event_handle=state.handle;
        let result:Result<i32>=(|| {let _current=context.enter()?;
            Ok(unsafe {(context.api.event_query)(event_handle)})})();
        match result {
            Ok(600)=>Poll::Pending,
            Ok(0) if context.healthy.load(Ordering::Acquire)=>{self.pending=false;state.completed=true;Poll::Ready(Ok(()))},
            Ok(code)=>Poll::Ready(Err(DataFlowError::Quarantined(format!("CUDA producer event/context query: {code}")))),
            Err(error)=>Poll::Ready(Err(DataFlowError::Quarantined(error.to_string()))),
        }
    }
    pub fn export(&self,views:Vec<super::ipc::IpcView>)->Result<super::ipc::DeviceIpcDescriptor> {
        let mut state=self.inner.state.lock();let context=&self.inner.context;
        let exported_handle=if let Some(existing)=state.exported {
            existing
        } else if let Some((pooled_handle,ipc_handle))=
            (!state.local && context.pool_events).then(|| context.take_exported_event()).flatten()
        {
            let unused_local=std::mem::replace(&mut state.handle,pooled_handle);
            if !context.return_local_event(unused_local) {
                let freed=context.enter().is_ok_and(|_current|unsafe {(context.api.event_free)(unused_local)}==0);
                if !freed {
                    std::mem::forget(context.clone());
                }
            }
            state.exported=Some(ipc_handle);
            ipc_handle
        } else {
            let _current=context.enter()?;
            let mut ipc_handle=abi::IpcHandle {bytes:[0;64]};
            check(unsafe {(context.api.event_export)(&mut ipc_handle,state.handle)},"event export")?;
            state.exported=Some(ipc_handle);
            ipc_handle
        };
        let uuid_bytes=context.device_uuid()?;
        Ok(super::ipc::DeviceIpcDescriptor {kind:context.device_kind(),fence_protocol:if views.is_empty() {1}else{0},read_only:false,shared_event:state.shared,uuid:uuid_bytes,event:exported_handle.bytes.to_vec(),views})
    }
    pub fn remote_recorded(&mut self) {self.recorded=true;self.pending=true;}
    pub fn remote_exposed(&mut self) {self.pending=true;}
}
impl Drop for ProducerEvent {
    fn drop(&mut self) {if self.pending {self.inner.state.lock().unknown=true;}}
}
impl Drop for Event {
    fn drop(&mut self) {
        let state=self.state.get_mut();
        if state.unknown {std::mem::forget(self.context.clone());return;}
        if self.context.pool_events && self.context.healthy.load(Ordering::Acquire) {
            if let Some(ipc_handle)=state.exported {
                if state.completed {
                    let rearmed=match self.context.api.event_rearm {
                        Some(rearm)=>self.context.enter().is_ok_and(|_current|unsafe {rearm(state.handle)}==0),
                        None=>true,
                    };
                    if rearmed && self.context.return_exported_event(state.handle,ipc_handle) {
                        return;
                    }
                }
            } else if (!state.local || state.completed) && self.context.return_local_event(state.handle) {
                return;
            }
        }
        let event_handle=state.handle;
        let freed=self.context.enter().is_ok_and(|_current|unsafe {(self.context.api.event_free)(event_handle)}==0);
        if !freed {std::mem::forget(self.context.clone());}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::faults::{self,Counts};
    fn pair()->(ProducerEvent,ProducerEvent) {
        faults::reset(Counts::default());let context=Context::new(Arc::new(faults::api()),0).unwrap();
        let a=ProducerEvent::new(context.clone()).unwrap();let mut b=ProducerEvent::new(context).unwrap();
        assert!(b.share(&a).unwrap());(a,b)
    }
    #[test]
    fn same_stream_members_hold_event_until_last_safe_member() {
        let (mut a,mut b)=pair();assert_eq!(faults::counts().event_frees,1,"discard unused per-component event");
        unsafe {a.record(2usize as Handle).unwrap();b.record(2usize as Handle).unwrap();}
        assert!(a.poll().is_ready());drop(a);assert_eq!(faults::counts().event_frees,1);
        assert!(b.poll().is_ready());drop(b);assert_eq!(faults::counts().event_frees,2);
    }
    #[test]
    fn unknown_member_is_not_cleared_by_another_members_successful_query() {
        let (mut a,mut b)=pair();a.remote_exposed();a.remote_recorded();b.remote_exposed();
        assert!(a.poll().is_ready());drop(b);drop(a);assert_eq!(faults::counts().event_frees,1);
    }
    #[test]
    fn local_members_reject_an_unjoined_stream_before_cuda_record() {
        let (mut a,mut b)=pair();unsafe {a.record(2usize as Handle).unwrap();assert!(b.record(4usize as Handle).is_err());}
        assert_eq!(faults::counts().event_records,1);assert!(a.poll().is_ready());
    }
    #[test]
    fn different_devices_do_not_share_completion_events() {
        faults::reset(Counts::default());
        let a=ProducerEvent::new(Context::new(Arc::new(faults::api()),0).unwrap()).unwrap();
        let mut b=ProducerEvent::new(Context::new(Arc::new(faults::api()),1).unwrap()).unwrap();
        assert!(!b.share(&a).unwrap());
    }
    #[test]
    fn shared_exports_reject_a_different_producer_process_before_exposure() {
        let (a,b)=pair();let (local,_peer)=UnixStream::pair().unwrap();a.bind_peer(&local).unwrap();
        let directory=tempfile::tempdir().unwrap();let socket=directory.path().join("peer.sock");
        let listener=std::os::unix::net::UnixListener::bind(&socket).unwrap();
        let child=std::process::Command::new("python3").args(["-c",
            "import socket,sys;s=socket.socket(socket.AF_UNIX);s.connect(sys.argv[1]);s.recv(1)"])
            .arg(&socket).spawn().unwrap();
        let (channel,_)=listener.accept().unwrap();assert!(b.bind_peer(&channel).is_err());
        drop(channel);assert!(child.wait_with_output().unwrap().status.success());
    }
    #[test]
    fn exposed_event_cannot_join_a_new_member() {
        let (mut a,mut b)=pair();a.remote_exposed();assert!(b.share(&a).is_err());
    }
    #[test]
    fn pooled_exported_event_reuses_handle_only_after_clean_completion() {
        faults::reset(Counts::default());
        let context=Context::new_with_kind_pooled(crate::memory::DeviceKind::Cuda,Arc::new(faults::api()),0,true).unwrap();
        {
            let mut first=ProducerEvent::new(context.clone()).unwrap();
            let _descriptor=first.export(Vec::new()).unwrap();
            first.remote_exposed();
            first.remote_recorded();
            assert!(matches!(first.poll(),Poll::Ready(Ok(()))));
        }
        assert_eq!(faults::counts().event_creates,1);
        assert_eq!(faults::counts().event_exports,1);
        assert_eq!(faults::counts().event_frees,0);
        {
            let mut second=ProducerEvent::new(context.clone()).unwrap();
            let _descriptor=second.export(Vec::new()).unwrap();
            second.remote_exposed();
            second.remote_recorded();
            assert!(matches!(second.poll(),Poll::Ready(Ok(()))));
        }
        assert_eq!(faults::counts().event_creates,2);
        assert_eq!(faults::counts().event_exports,1);
        assert_eq!(faults::counts().event_frees,0);
        {
            let mut abandoned=ProducerEvent::new(context.clone()).unwrap();
            let _descriptor=abandoned.export(Vec::new()).unwrap();
            abandoned.remote_exposed();
        }
        assert_eq!(faults::counts().event_exports,1);
        {
            let mut third=ProducerEvent::new(context.clone()).unwrap();
            let _descriptor=third.export(Vec::new()).unwrap();
            third.remote_exposed();
            third.remote_recorded();
            assert!(matches!(third.poll(),Poll::Ready(Ok(()))));
        }
        assert_eq!(faults::counts().event_exports,2);
    }
}
