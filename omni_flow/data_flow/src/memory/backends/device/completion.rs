//! Native DMA completion wakes the shared runtime directly, without a timer.
//! The callback only resolves a scalar result; it never calls CUDA or releases
//! CUDA owners. NativeWave retains the physical fence and quarantine authority.
use super::*;
use omni_native_runtime::promise::{promise, Resolver};

unsafe extern "C" fn completed(_stream:Handle,status:std::ffi::c_int,data:Handle) {
    let resolver=Box::from_raw(data.cast::<Resolver<std::ffi::c_int>>());
    resolver.resolve(status);
}

fn record(context:&Arc<Context>,stream:usize)->Result<omni_native_runtime::promise::Promise<std::ffi::c_int>> {
    let (resolver,pending)=promise();
    let data=Box::into_raw(Box::new(resolver));
    let submitted={
        let _current=match context.enter() {
            Ok(current)=>current,
            Err(error)=>{unsafe {drop(Box::from_raw(data));}return Err(error);},
        };
        unsafe {(context.api.stream_callback)(stream as Handle,completed,data.cast(),0)}
    };
    if submitted!=0 {
        // A rejected registration owns no callback. Already accepted DMA still
        // lacks a completion proof; the caller must quarantine its wave.
        unsafe {drop(Box::from_raw(data));}
        return Err(DataFlowError::Quarantined(format!("CUDA DMA callback registration: {submitted}")));
    }
    Ok(pending)
}

async fn observe(context:Arc<Context>,pending:omni_native_runtime::promise::Promise<std::ffi::c_int>)->Result<()> {
    // CUDA invokes this status-bearing callback even after a device error.
    // Dropping the observer leaves the callback's resolver independently owned;
    // it cannot turn the caller's pending DMA into a completed/reusable wave.
    let status=pending.await.ok_or_else(||DataFlowError::Quarantined("CUDA DMA callback stopped".into()))?;
    check(status,"DMA completion callback").map_err(|e|DataFlowError::Quarantined(e.to_string()))?;
    if !context.healthy.load(Ordering::Acquire) {return Err(DataFlowError::Quarantined("CUDA context restore".into()));}
    Ok(())
}

pub(super) async fn wait(context:Arc<Context>,stream:usize)->Result<()> {
    let pending=record(&context,stream)?;
    observe(context,pending).await
}

/// Capture the submitting compute thread's actual completion boundary without
/// allocating a completion-only CUDA stream when callers only need stream drain.
pub fn record_compute_wait(ordinal:u32,stream:u64)->Result<impl std::future::Future<Output=Result<()>>+Send> {
    record_compute_wait_for_kind(runtime::active_device_kind(),ordinal,stream)
}

/// Enqueue asynchronous device-to-device copies on an existing accelerator
/// compute stream without blocking the host CPU or creating extra streams.
///
/// # Safety
/// Caller guarantees every `(dst, src, bytes)` range points to valid,
/// non-overlapping device memory on `ordinal` that stays alive through
/// `stream`'s completion fence.
pub unsafe fn enqueue_device_to_device_copies(
    ordinal: u32,
    stream: u64,
    copies: &[(u64, u64, usize)],
) -> Result<()> {
    if copies.is_empty() {
        return Ok(());
    }
    let context = compute_context_for_kind(runtime::active_device_kind(), ordinal, stream)?;
    let _current = context.enter()?;
    let raw_stream = stream as usize as Handle;
    for &(dst, src, bytes) in copies {
        if bytes == 0 {
            continue;
        }
        check(
            (context.api.d2d)(dst, src, bytes, raw_stream),
            "device-to-device async copy",
        )?;
    }
    Ok(())
}

pub(super) fn record_compute_wait_for_kind(kind:crate::memory::DeviceKind,ordinal:u32,stream:u64)->Result<impl std::future::Future<Output=Result<()>>+Send> {
    let context=compute_context_for_kind(kind,ordinal,stream)?;
    let pending=record(&context,stream as usize)?;
    Ok(async move {
        observe(context,pending).await
    })
}

/// Capture the submitting compute thread's actual completion boundary.
/// Registration is local and nonblocking; the returned Future owns observation.
/// Its owner must retain it until physical completion, including cancellation.
pub fn record_compute_stream(ordinal:u32,stream:u64)->Result<impl std::future::Future<Output=Result<ComputeStreamProof>>+Send> {
    let context=compute_context(ordinal,stream)?;
    record_compute_context(context,stream)
}

pub(super) fn record_compute_context(context:Arc<Context>,stream:u64)->Result<impl std::future::Future<Output=Result<ComputeStreamProof>>+Send> {
    let pending=record(&context,stream as usize)?;
    Ok(async move {
        observe(context.clone(),pending).await?;
        let stream=context.take_completion_stream()?;
        Ok(ComputeStreamProof {context,stream})
    })
}

/// Unforgeable local proof of one captured numerical boundary. Completion-only
/// IPC events use an independent nonblocking stream: later model work, including
/// work waiting for this publication, cannot become a new dependency.
pub struct ComputeStreamProof {context:Arc<Context>,stream:usize}
impl ComputeStreamProof {
    pub fn ordinal(&self)->u32 {self.context.ordinal}
    pub fn stream(&self)->u64 {self.stream as u64}
}
impl Drop for ComputeStreamProof {
    fn drop(&mut self) {
        self.context.return_completion_stream(self.stream);
        if !self.context.healthy.load(Ordering::Acquire) {
            std::mem::forget(self.context.clone());
        }
    }
}

/// Confirm actual numerical work without allocating a dummy tensor or pool.
/// The caller retains its model/resource owner until this proof is delivered.
pub async fn wait_compute_stream(ordinal:u32,stream:u64)->Result<()> {
    let context=compute_context(ordinal,stream)?;
    wait(context,stream as usize).await
}

pub(super) fn compute_context(ordinal:u32,stream:u64)->Result<Arc<Context>> {
    compute_context_for_kind(runtime::active_device_kind(),ordinal,stream)
}

pub(super) fn compute_context_for_kind(kind:crate::memory::DeviceKind,ordinal:u32,stream:u64)->Result<Arc<Context>> {
    let context=Context::shared_for_kind(kind,ordinal)?;
    {
        let _current=context.enter()?;
        if stream!=0 {
            let mut actual=std::ptr::null_mut();
            check(unsafe {(context.api.stream_context)(stream as usize as Handle,&mut actual)},"compute stream context")?;
            if actual!=context.handle {return Err(DataFlowError::Invalid("foreign compute stream context".into()));}
        }
    }
    Ok(context)
}

/// A dependency event belongs to the original request's compute ledger. This
/// object is NOT a physical completion proof and cannot authorize any reuse.
/// Preparation validates both streams before submitting either driver command.
pub struct ComputeDependency {
    context:Arc<Context>,
    event:usize,
    source:u64,
    target:u64,
    submitted:bool,
    fence_confirmed:bool,
}
impl ComputeDependency {
    fn prepare(context:Arc<Context>,source:u64,target:u64)->Result<Self> {
        let mut event=std::ptr::null_mut();
        {
            let _current=context.enter()?;
            for stream in [source,target] {
                if stream!=0 {
                    let mut actual=std::ptr::null_mut();
                    check(unsafe {(context.api.stream_context)(stream as usize as Handle,&mut actual)},"dependency stream context")?;
                    if actual!=context.handle {return Err(DataFlowError::Invalid("foreign dependency stream context".into()));}
                }
            }
            check(unsafe {(context.api.event_create)(&mut event,2)},"compute dependency event create")?;
        }
        Ok(Self{context,event:event as usize,source,target,submitted:false,fence_confirmed:false})
    }
    /// Place this value on the SAME original request ledger before enqueue.
    /// Any error after entering this method may include an earlier asynchronous
    /// device failure. Keep that ledger/owner Unknown until real terminal fence.
    pub fn enqueue(&mut self)->Result<()> {
        if self.submitted {return Err(DataFlowError::Invalid("compute dependency already submitted".into()));}
        let _current=self.context.enter()?;
        self.submitted=true;
        let recorded=unsafe {(self.context.api.event_record)(self.event as Handle,self.source as usize as Handle)};
        if recorded!=0 {return Err(DataFlowError::Quarantined(format!("compute dependency record: {recorded}")));}
        let waited=unsafe {(self.context.api.stream_wait_event)(self.target as usize as Handle,self.event as Handle,0)};
        if waited!=0 {return Err(DataFlowError::Quarantined(format!("compute dependency wait enqueue: {waited}")));}
        Ok(())
    }
    /// Submission provenance only, never a physical completion proof. A
    /// failure before event_record leaves this false; after the first driver
    /// submission the original request must retain this event until its fence.
    pub fn submission_started(&self)->bool {self.submitted}
    /// Only the original resource owner, after observing its actual physical
    /// compute/IO fence, may release this event. Enqueue alone is insufficient.
    pub fn physical_fence_confirmed(&mut self) {self.fence_confirmed=true;}
}
impl Drop for ComputeDependency {
    fn drop(&mut self) {
        if self.submitted && !self.fence_confirmed {
            // Accidental observer loss cannot release the sole dependency
            // owner. Normal/Unknown request paths keep this on their ledger.
            std::mem::forget(self.context.clone());return;
        }
        let freed=self.context.enter().is_ok_and(|_current|
            unsafe {(self.context.api.event_free)(self.event as Handle)}==0);
        if !freed {self.context.healthy.store(false,Ordering::Release);std::mem::forget(self.context.clone());}
    }
}
/// Prepare a nonblocking dependency over the real primary CUDA context. This
/// does not enqueue work, wait on CPU, create an executor, or prove completion.
pub fn prepare_compute_dependency(ordinal:u32,source:u64,target:u64)->Result<ComputeDependency> {
    let context=compute_context(ordinal,source)?;
    ComputeDependency::prepare(context,source,target)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::abi::faults::{self,Counts};
    use std::{future::Future,task::{Context as PollContext,Poll,Waker}};
    #[test]
    fn captured_compute_is_pending_until_original_callback_and_uses_independent_stream() {
        faults::reset(Counts {callback_pending:true,..Counts::default()});
        let context=Context::new(Arc::new(faults::api()),0).unwrap();
        let mut captured=Box::pin(record_compute_context(context,17).unwrap());
        let mut cx=PollContext::from_waker(Waker::noop());
        assert!(matches!(captured.as_mut().poll(&mut cx),Poll::Pending));
        assert_eq!(faults::counts().stream_creates,0);
        faults::complete_callback();
        let proof=match captured.as_mut().poll(&mut cx) {Poll::Ready(Ok(proof))=>proof,_=>panic!("original callback must resolve")};
        assert_ne!(proof.stream(),17);
        assert_eq!(faults::counts().callbacks,1);
        assert_eq!(faults::counts().stream_creates,1);
        // A subsequent unresolved model-stream callback cannot change this proof.
        let tail=record(&proof.context,17).unwrap();
        assert!(!tail.is_ready());
        assert_eq!(proof.ordinal(),0);
        drop(proof);
        assert_eq!(faults::counts().stream_frees,1);
        faults::complete_callback();
    }
    #[test]
    fn failed_original_compute_never_creates_completion_proof() {
        faults::reset(Counts {fail_callback_status:true,..Counts::default()});
        let context=Context::new(Arc::new(faults::api()),0).unwrap();
        let result=omni_native_runtime::task::block_on(record_compute_context(context,17).unwrap());
        assert!(matches!(result,Err(DataFlowError::Quarantined(_))));
        assert_eq!(faults::counts().stream_creates,0);
    }
    #[test]
    fn dependency_only_enqueues_and_requires_original_physical_fence() {
        faults::reset(Counts::default());
        let context=Context::new(Arc::new(faults::api()),0).unwrap();
        let mut dependency=ComputeDependency::prepare(context,17,23).unwrap();
        assert_eq!(faults::counts().event_records,0);
        dependency.enqueue().unwrap();
        assert_eq!(faults::counts().event_records,1);
        assert_eq!(faults::counts().stream_event_waits,1);
        assert_eq!(faults::counts().fences,0);
        assert_eq!(faults::counts().callbacks,0);
        dependency.physical_fence_confirmed();drop(dependency);
        assert_eq!(faults::counts().event_frees,1);
    }
    #[test]
    fn dependency_foreign_context_rejects_before_event_creation_or_enqueue() {
        faults::reset(Counts{foreign_stream:true,..Counts::default()});
        let context=Context::new(Arc::new(faults::api()),0).unwrap();
        assert!(matches!(ComputeDependency::prepare(context,17,23),Err(DataFlowError::Invalid(_))));
        assert_eq!(faults::counts().event_creates,0);
        assert_eq!(faults::counts().event_records,0);
    }
    #[test]
    fn dependency_wait_error_retains_event_without_claiming_physical_completion() {
        faults::reset(Counts{fail_stream_event_wait:true,..Counts::default()});
        let context=Context::new(Arc::new(faults::api()),0).unwrap();
        let mut dependency=ComputeDependency::prepare(context,17,23).unwrap();
        assert!(matches!(dependency.enqueue(),Err(DataFlowError::Quarantined(_))));
        assert_eq!(faults::counts().event_records,1);
        drop(dependency);
        assert_eq!(faults::counts().event_frees,0);
    }

}
