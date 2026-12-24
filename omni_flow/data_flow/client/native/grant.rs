//! Python tensors are views of a real native grant. DLPack destruction only
//! releases a view reference; explicit CPU close or a CUDA event fences access.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use omni_flow_data_flow_v2::types::{DataFlowError,Result as NativeResult};
use crate::{client::{Client,error},tensor::{prepare_tensor_for_device,TensorOwner}};
use omni_flow_data_flow_v2::{sdk::RpcClient,
    service::protocol::ProducerAttach,
    global_param::request_refs::RankComponent,
    tmp_param::TensorSpec};
use omni_native_runtime::io::StateMutex as Mutex;
use pyo3::{prelude::*,exceptions::{PyRuntimeError,PyValueError}};
use std::{ffi::c_void,path::Path,sync::{Arc,atomic::{AtomicUsize,Ordering}},task::Poll,time::Duration};

pub(crate) use omni_flow_data_flow_v2::sdk::grant::Backend;
struct State {backend:Option<Backend>,recorded:bool,closed:bool,copy_poisoned:bool,copy_reserved:bool,copy_closing:bool,checkpoint_exports_closed:bool}
impl State {
    fn check_copy(&self)->PyResult<()> {self.check_copy_owned().map_err(error)}
    fn check_access(&self)->PyResult<()> {self.check_access_owned().map_err(error)}
    fn check_copy_owned(&self)->NativeResult<()> {
        if self.copy_poisoned {return Err(DataFlowError::Quarantined("native tensor copy has an unknown physical fence; grant quarantined".into()));}
        Ok(())
    }
    fn check_access_owned(&self)->NativeResult<()> {
        self.check_copy_owned()?;
        if self.copy_reserved || self.copy_closing {return Err(DataFlowError::Busy("native grant has a reserved tensor copy or is closing".into()));}
        Ok(())
    }
    fn check_export(&self)->PyResult<()> {self.check_export_owned().map_err(error)}
    fn check_export_owned(&self)->NativeResult<()> {
        self.check_access_owned()?;
        if self.checkpoint_exports_closed {return Err(DataFlowError::Busy("retained compute borrow no longer permits new views".into()));}
        Ok(())
    }
}
#[path="grant_copy.rs"] mod tensor_copy;
#[path="grant_transfer.rs"] mod tensor_transfer;
pub(crate) use tensor_transfer::{PreparedGrantTransfer,GrantTransferBinding,NativeByteBinding};
pub(crate) use tensor_copy::{PreparedTensorCopy,TensorCopyBinding,TensorCopy,PreparedSegmentCopy,TensorSegmentBinding};
struct GrantOwner {state:Mutex<State>,copy_changed:omni_native_runtime::io::Notify,views:AtomicUsize,device:Option<u32>,device_target:Option<omni_flow_data_flow_v2::memory::DeviceTarget>,read_only:bool,pid:u32,_client:Arc<RpcClient>}
impl NativeGrant {
    pub(crate) fn endpoint_is_host(&self)->bool {self.owner.device.is_none()}
    pub(crate) fn endpoint_live_views(&self)->usize {self.owner.views.load(Ordering::Acquire)}
    pub(crate) fn endpoint_same_owner(&self,other:&Self)->bool {Arc::ptr_eq(&self.owner,&other.owner)}
    /// Read-only preflight of the original local mapping. This exports no
    /// view, reopens no borrow and changes no completion state. Actual claim
    /// and DLPack export must still revalidate under their original locks.
    pub(crate) fn validate_tensor_view_owned(&self,index:usize,spec:&TensorSpec)->NativeResult<()> {
        self.owner.check_pid_owned()?;
        let mut state=self.owner.state.lock();state.check_access_owned()?;
        if state.closed||state.recorded {return Err(DataFlowError::Busy("native grant no longer permits compute views".into()));}
        let backend=state.backend.as_mut().ok_or_else(||DataFlowError::Invalid("native grant mapping is absent".into()))?;
        let (address,bytes)=unsafe {match backend {
            Backend::Host(grant)=>grant.views()?.get(index).map(|v|(v.address as u64,v.bytes)),
            Backend::DeviceRead(grant)=>Some(grant.view_bounds(index)?),
            Backend::DeviceWrite(grant)=>Some(grant.view_bounds(index)?),
        }}.ok_or_else(||DataFlowError::Invalid("native grant view index out of range".into()))?;
        crate::tensor::validate_tensor_layout_for_device_owned(spec,address,bytes,self.owner.device_target)
    }
    /// Typed numerical view of the original imported grant. Shared with the
    /// Python descriptor adapter; no JSON/Python method round trip is needed
    /// for native request binding. This is local view export, never MM IO.
    pub(crate) fn dlpack_typed(&self,py:Python<'_>,index:usize,spec:&TensorSpec)->PyResult<Py<PyAny>> {
        self.owner.check_pid()?;
        let tensor=omni_native_runtime::bindings::python::with_native_state(&self.owner.state,py,|state| {
            state.check_export()?;
            if state.closed || state.recorded {return Err(PyRuntimeError::new_err("native grant no longer permits new views"));}
            let (address,bytes)=unsafe {match state.backend.as_mut().unwrap() {
                Backend::Host(grant)=>grant.views().map_err(error)?.get(index).map(|v|(v.address as u64,v.bytes)),
                Backend::DeviceRead(grant)=>grant.views().map_err(error)?.get(index).map(|v|(v.address,v.bytes)),
                Backend::DeviceWrite(grant)=>grant.views().map_err(error)?.get(index).map(|v|(v.address,v.bytes)),
            }}.ok_or_else(||PyValueError::new_err("native grant view index out of range"))?;
            // Retain under the state lock, preserving the original export/
            // close race boundary and exact per-slot bounds validation.
            prepare_tensor_for_device(spec,address,bytes,self.owner.device_target,self.owner.clone())
        })?;
        tensor.into_capsule(py)
    }

    pub(crate) async fn close_native_owned(&self)->NativeResult<()> {
        self.owner.check_pid_owned()?;
        self.owner.close_owned().await
    }
    pub(crate) async fn close_owned(&self)->PyResult<()> {
        self.close_native_owned().await.map_err(error)
    }
}
impl GrantOwner {
    fn check_pid(&self)->PyResult<()> { self.check_pid_owned().map_err(error) }
    fn check_pid_owned(&self)->NativeResult<()> {if self.pid!=std::process::id() {Err(DataFlowError::Busy("native grants cannot be inherited across fork".into()))} else {Ok(())}}
}
impl Drop for GrantOwner {
    fn drop(&mut self) {
        if self.pid!=std::process::id() {
            // Do not invoke CUDA close or a channel shutdown from the forked
            // child. Its copied mappings/FDs disappear at process exit.
            if let Some(backend)=self.state.get_mut().backend.take() {std::mem::forget(backend);}
        }
    }
}
impl TensorOwner for GrantOwner {
    fn retain_view(&self) {self.views.fetch_add(1,Ordering::AcqRel);}
    fn release_view(self:Arc<Self>) {self.views.fetch_sub(1,Ordering::AcqRel);}
}
#[pyclass(name="NativeGrant")]
#[derive(Clone)]
pub struct NativeGrant {owner:Arc<GrantOwner>,completions:Arc<crate::completion::Worker>}

impl crate::completion::Completion for GrantOwner {
    fn poll_complete(&self)->bool {
        let Some(mut state)=self.state.try_lock() else {return false;};
        if state.copy_poisoned {return true;}
        if state.closed {return true;}
        let result=match state.backend.as_mut().unwrap() {
            Backend::Host(_)=>return true,
            Backend::DeviceRead(grant)=>grant.poll(),
            Backend::DeviceWrite(grant)=>grant.poll(),
        };
        match result {
            Poll::Pending=>false,
            Poll::Ready(Ok(()))=>{state.closed=true;state.backend.take();true},
            // Backend failure is sticky. Keep it visible to explicit wait;
            // dropping the last owner quarantines, never fabricates D.
            Poll::Ready(Err(_))=>true,
        }
    }
}

pub(crate) fn attach_grant(client:&Client,py:Python<'_>,request:u64,operation:u64,rank:u32,component:u32,
    ordinal:u32,is_host:bool,read_only:bool)->PyResult<NativeGrant> {
    let owner=client.inner.owner().map_err(error)?;
    attach_owned_grant(client,py,owner,request,operation,rank,component,ordinal,is_host,read_only)
}
pub(crate) fn attach_owned_grant(client:&Client,py:Python<'_>,owner:omni_flow_data_flow_v2::lifecycle::OwnerToken,
    request:u64,operation:u64,rank:u32,component:u32,ordinal:u32,is_host:bool,read_only:bool)->PyResult<NativeGrant> {
    client.inner.owner().map_err(error)?;
    if request==0 || operation==0 {return Err(PyValueError::new_err("request/operation must be nonzero"));}
    let attach=ProducerAttach {owner,request,operation,participant:RankComponent {rank,component}};
    let backend=py.without_gil(||omni_native_runtime::task::block_on(attach_backend_with_client_async(&client.inner,&attach,ordinal,is_host,read_only))).map_err(error)?;
    Ok(from_backend(client,backend,ordinal,is_host,read_only))
}

pub(crate) fn attach_backend(socket:&Path,attach:&ProducerAttach,ordinal:u32,is_host:bool,read_only:bool)
    ->omni_flow_data_flow_v2::types::Result<Backend> {
    omni_native_runtime::task::block_on(attach_backend_async(socket,attach,ordinal,is_host,read_only))
}
pub(crate) async fn attach_backend_async(socket:&Path,attach:&ProducerAttach,ordinal:u32,is_host:bool,read_only:bool)
    ->omni_flow_data_flow_v2::types::Result<Backend> {
    // NativeGrant retains the imported backend, enforces read-only access and
    // joins CPU/CUDA users before close. No second attachment implementation.
    unsafe {omni_flow_data_flow_v2::sdk::grant::attach_backend_async(
        socket,attach,ordinal,is_host,read_only).await}
}
pub(crate) async fn attach_backend_with_client_async(
    client:&omni_flow_data_flow_v2::sdk::RpcClient,
    attach:&ProducerAttach,
    ordinal:u32,
    is_host:bool,
    read_only:bool,
) -> omni_flow_data_flow_v2::types::Result<Backend> {
    unsafe {omni_flow_data_flow_v2::sdk::grant::attach_backend_with_client_async(
        client,attach,ordinal,is_host,read_only).await}
}

pub(crate) fn from_backend(client:&Client,backend:Backend,ordinal:u32,is_host:bool,read_only:bool)->NativeGrant {
    from_backend_owned(client.inner.clone(),client.completions.clone(),backend,ordinal,is_host,read_only)
}
pub(crate) fn from_backend_owned(client:Arc<RpcClient>,completions:Arc<crate::completion::Worker>,backend:Backend,ordinal:u32,is_host:bool,read_only:bool)->NativeGrant {
    let device_target = if is_host {
        None
    } else {
        let kind = match &backend {
            Backend::Host(_) => None,
            Backend::DeviceRead(grant) => Some(grant.device_kind()),
            Backend::DeviceWrite(grant) => Some(grant.device_kind()),
        };
        kind.map(|kind| omni_flow_data_flow_v2::memory::DeviceTarget { kind, ordinal })
    };
    NativeGrant {owner:Arc::new(GrantOwner {state:Mutex::new(State {backend:Some(backend),recorded:false,closed:false,copy_poisoned:false,copy_reserved:false,copy_closing:false,checkpoint_exports_closed:false}),copy_changed:omni_native_runtime::io::Notify::new(),
        views:AtomicUsize::new(0),device:(!is_host).then_some(ordinal),device_target,read_only,pid:std::process::id(),_client:client}),completions}
}

#[pymethods]
impl NativeGrant {
    #[getter] fn live_views(&self)->PyResult<usize> {self.owner.check_pid()?;Ok(self.owner.views.load(Ordering::Acquire))}
    #[getter] fn read_only(&self)->PyResult<bool> {self.owner.check_pid()?;Ok(self.owner.read_only)}
    #[getter] fn device(&self)->PyResult<Option<u32>> {self.owner.check_pid()?;Ok(self.owner.device)}
    #[getter] fn closed(&self,py:Python<'_>)->PyResult<bool> {self.owner.check_pid()?;Ok(omni_native_runtime::bindings::python::with_native_state(&self.owner.state,py,|state|state.closed))}
    /// Authorize use through an already imported pool mapping. This exposes no
    /// address and must run before the framework touches the granted pages;
    /// completion still requires the actual joined stream/Host close.
    fn authorize_pool_access(&self,py:Python<'_>)->PyResult<()> {
        self.owner.check_pid()?;
        py.without_gil(||self.authorize_native())
    }

    /// Copy into a pre-admitted Host grant; completion retains both owners.
    /// Caller keeps the tensor immutable until physical completion. Cancelling
    /// the observer alone does not permit reuse; close_async drains accepted IO.
    #[pyo3(signature=(tensor,index,offset,stream,event_loop,port))]
    fn copy_from_tensor_async(&self,py:Python<'_>,tensor:Py<PyAny>,index:usize,offset:usize,stream:Option<u64>,
        event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        self.owner.check_pid()?;
        let reservation=py.without_gil(||self.reserve_copy())?;
        let copy=tensor_copy::TensorCopy::capture(py,tensor,stream,false)?;
        self.owner.check_pid()?;let grant=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {let _reservation=reservation;grant.copy_tensor(copy,index,offset).await},|(),py|Ok(py.None()),|e:PyErr|e,||Ok(()))
    }
    /// Restore a pre-admitted Host grant into exclusive framework storage.
    /// Caller must not access/reuse the destination until physical completion.
    #[pyo3(signature=(tensor,index,offset,stream,event_loop,port))]
    fn copy_to_tensor_async(&self,py:Python<'_>,tensor:Py<PyAny>,index:usize,offset:usize,stream:Option<u64>,
        event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        self.owner.check_pid()?;
        let reservation=py.without_gil(||self.reserve_copy())?;
        let copy=tensor_copy::TensorCopy::capture(py,tensor,stream,true)?;
        self.owner.check_pid()?;let grant=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {let _reservation=reservation;grant.copy_tensor(copy,index,offset).await},|(),py|Ok(py.None()),|e:PyErr|e,||Ok(()))
    }

    /// Restore all fields under one reservation and one physical completion.
    /// Validation is all-or-nothing, IO is not transactional: after any IO error
    /// callers must discard the restored state. Cancellation retains native work.
    #[pyo3(signature=(bindings,event_loop,port))]
    fn copy_to_tensors_async(&self,py:Python<'_>,bindings:Vec<TensorCopyBinding>,
        event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let copies=PreparedTensorCopy::restore(py,self.clone(),bindings)?;
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {copies.run().await.0},|(),py|Ok(py.None()),|e:PyErr|e,||Ok(()))
    }

    /// Synchronous numerical consumers join native IO without a Python loop.
    fn join_copy_to_tensors(&self,py:Python<'_>,bindings:Vec<TensorCopyBinding>)->PyResult<()> {
        let copies=PreparedTensorCopy::restore(py,self.clone(),bindings)?;
        py.without_gil(||omni_native_runtime::task::block_on(async move {copies.run().await.0}))
    }

    #[pyo3(signature=(bindings,event_loop,port))]
    fn copy_segments_to_tensors_async(&self,py:Python<'_>,bindings:Vec<tensor_copy::TensorSegmentBinding>,
        event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let copies=tensor_copy::PreparedSegmentCopy::restore(py,self.clone(),bindings)?;
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {copies.run().await},|(),py|Ok(py.None()),|e:PyErr|e,||Ok(()))
    }

    /// Return a DLPack capsule, never a Python integer address. Spec offsets are
    /// relative to the exact slot in this grant, not to the entire mapped pool.
    fn dlpack(&self,py:Python<'_>,index:usize,spec_json:&str)->PyResult<Py<PyAny>> {
        self.owner.check_pid()?;
        let spec:TensorSpec=serde_json::from_str(spec_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        self.dlpack_typed(py,index,&spec)
    }
    /// The stream must join every consumer/producer stream that used these
    /// tensors. All DLPack-derived views must be gone before recording.
    pub(crate) fn record_completion(&self,py:Python<'_>,stream:u64)->PyResult<()> {
        self.owner.check_pid()?;
        py.without_gil(||self.record_native(stream))
    }

    fn prepare_checkpoints(&self,py:Python<'_>)->PyResult<()> {
        self.owner.check_pid()?;
        py.without_gil(||self.prepare_checkpoints_native())
    }
    /// Local ordering only; keeps the original request grant open and performs
    /// no MM IO. Record on the actual compute/copy thread before yielding.
    fn record_checkpoint(&self,py:Python<'_>,stream:u64)->PyResult<()> {
        self.owner.check_pid()?;
        py.without_gil(||self.record_checkpoint_native(stream))
    }

    fn wait_checkpoint(&self,py:Python<'_>)->PyResult<()> {
        self.owner.check_pid()?;
        py.without_gil(||omni_native_runtime::task::block_on(self.owner.wait_checkpoint()))
    }
    fn wait_checkpoint_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        self.owner.check_pid()?;let owner=self.owner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.wait_checkpoint().await},|(),py|Ok(py.None()),|e|e,||Ok(()))
    }

    /// Retain this exact recorded grant in the bounded native completion worker.
    /// Publication remains gated by the backend event and native D acknowledgement.
    fn record_completion_async(&self,py:Python<'_>,stream:u64)->PyResult<()> {
        self.record_completion(py,stream)?;
        py.without_gil(||self.completions.submit(self.owner.clone())).map_err(PyRuntimeError::new_err)?;
        Ok(())
    }
    /// Nonblocking real CUDA-event query. Successful completion closes the
    /// imported mappings and sends the native D acknowledgement to the MM.
    pub(crate) fn poll(&self,py:Python<'_>)->PyResult<bool> {
        self.owner.check_pid()?;
        py.without_gil(||self.poll_native())
    }

    /// Wait on the actual imported CUDA event without a Python poller/thread.
    /// A timeout does not close the grant or manufacture a completion fence.
    #[pyo3(signature=(timeout=None))]
    fn wait_completion(&self,py:Python<'_>,timeout:Option<f64>)->PyResult<()> {
        self.owner.check_pid()?;
        if timeout.is_some_and(|v|!v.is_finite() || v<0.0) {
            return Err(PyValueError::new_err("invalid native completion timeout"));
        }
        py.without_gil(||omni_native_runtime::task::block_on(self.owner.wait_completion(timeout)))
    }
    #[pyo3(signature=(event_loop,port,timeout=None))]
    fn wait_completion_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,timeout:Option<f64>)->PyResult<Py<PyAny>> {
        self.owner.check_pid()?;
        if timeout.is_some_and(|v|!v.is_finite() || v<0.0) {return Err(PyValueError::new_err("invalid native completion timeout"));}
        let owner=self.owner.clone();
        omni_native_runtime::bindings::future::bound_future_to_python(py,event_loop,port,
            async move {owner.wait_completion(timeout).await},|(),py|Ok(py.None()),|e|e,||Ok(()))
    }

    /// CPU: all native CPU users must be joined. CUDA: completion must already
    /// be recorded and its actual event finished; pending work is not cancelled.
    pub(crate) fn close(&self,py:Python<'_>)->PyResult<()> {
        self.owner.check_pid()?;
        py.without_gil(||omni_native_runtime::task::block_on(self.owner.close()))
    }
    fn close_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        self.owner.check_pid()?;let owner=self.owner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.close().await},|(),py|Ok(py.None()),|e|e,||Ok(()))
    }
}

impl GrantOwner {
    async fn wait_checkpoint(&self)->PyResult<()> {self.wait_checkpoint_owned().await.map_err(error)}
    async fn wait_checkpoint_owned(&self)->NativeResult<()> {
        let mut backoff_us = 50u64;
        loop {
            {
                let mut state=self.state.lock_async().await;
                state.check_access_owned()?;
                if state.recorded {return Ok(());}
                if state.closed {return Err(DataFlowError::Busy("checkpoint requires an open retained grant".into()));}
                match state.backend.as_mut().unwrap() {
                    Backend::DeviceWrite(grant)=>if let Poll::Ready(result)=grant.poll_checkpoint() {return result;},
                    _=>return Err(DataFlowError::Invalid("checkpoint requires a retained native device writer".into())),
                }
            }
            omni_native_runtime::io::sleep(Duration::from_micros(backoff_us)).await.map_err(DataFlowError::from)?;
            backoff_us = (backoff_us * 2).min(250);
        }
    }
    async fn wait_completion(&self,timeout:Option<f64>)->PyResult<()> { self.wait_completion_owned(timeout).await.map_err(error) }
    async fn wait_completion_owned(&self,timeout:Option<f64>)->NativeResult<()> {
            let started=std::time::Instant::now();
            let mut backoff_us = 50u64;
            loop {
                {
                    let mut state=self.state.lock_async().await;
                    state.check_copy_owned()?;if state.closed {return Ok(());}
                    if !state.recorded {return Err(DataFlowError::Busy("record or close native access before waiting".into()));}
                    let outcome=match state.backend.as_mut().unwrap() {
                        Backend::Host(_)=>return Err(DataFlowError::Busy("join Host users and close before waiting".into())),
                        Backend::DeviceRead(grant)=>grant.poll(),
                        Backend::DeviceWrite(grant)=>grant.poll(),
                    };
                    if let Poll::Ready(result)=outcome {
                        result?;state.closed=true;state.backend.take();return Ok(());
                    }
                }
                if timeout.is_some_and(|v|started.elapsed().as_secs_f64()>=v) {
                    return Err(DataFlowError::Io(std::io::Error::new(std::io::ErrorKind::TimedOut,"native event remains pending; grant is retained")));
                }
                omni_native_runtime::io::sleep(Duration::from_micros(backoff_us)).await.map_err(DataFlowError::from)?;
                backoff_us = (backoff_us * 2).min(250);
            }
    }
    async fn close(&self)->PyResult<()> { self.close_owned().await.map_err(error) }
    async fn close_owned(&self)->NativeResult<()> {
            let mut state=loop {
                let mut changed=Box::pin(self.copy_changed.notified());
                changed.as_mut().enable();
                let mut state=self.state.lock_async().await;
                if !state.copy_reserved {break state;}
                state.copy_closing=true;
                drop(state);
                changed.await;
            };
            state.check_copy_owned()?;if state.closed {return Ok(());}
            if self.views.load(Ordering::Acquire)!=0 {return Err(DataFlowError::Busy("native tensor views are still alive".into()));}
            let recorded=state.recorded;
            match state.backend.as_mut().unwrap() {
                Backend::Host(grant)=>unsafe {grant.close_async().await}?,
                Backend::DeviceRead(grant)=> {if !recorded {return Err(DataFlowError::Busy("record the consumer stream before closing CUDA grant".into()));}
                    match grant.poll() {Poll::Pending=>return Err(DataFlowError::Busy("CUDA completion is pending; poll before close".into())),Poll::Ready(result)=>result?}},
                Backend::DeviceWrite(grant)=> {if !recorded {return Err(DataFlowError::Busy("record the producer stream before closing CUDA grant".into()));}
                    match grant.poll() {Poll::Pending=>return Err(DataFlowError::Busy("CUDA completion is pending; poll before close".into())),Poll::Ready(result)=>result?}},
            }
            state.closed=true;state.backend.take();Ok(())
    }
}


/// Immutable local capability carrier. Only explicit process transport serializes it.
#[pyclass(frozen)]
#[derive(Clone)]
pub struct NativeCapabilities {pub(crate) values:Vec<serde_json::Value>}
#[pymethods]
impl NativeCapabilities {
    fn to_json(&self)->String {serde_json::to_string(&self.values).unwrap()}
    fn __len__(&self)->usize {self.values.len()}
}

/// Shared owners, not a second grant state machine. Partial failures never lose
/// successful handles; every operation visits all items and reports all errors.
type ForwardClose = omni_native_runtime::io::receipt::Receipt<Arc<Vec<DataFlowError>>>;
#[derive(Default)]
struct ForwardState {
    // Outer None means unbound; Some(None) is the original CPU stream binding.
    stream: Option<Option<u64>>,
    stream_owner: Option<Py<PyAny>>,
    recording: bool,
    closing: bool,
    submitted: bool,
    private_producer: bool,
    close: Option<ForwardClose>,
    // The same request projection mounted on the original workspace/worker
    // owners. Activation-only requests use this existing batch as their anchor.
    // A successful grant close alone does not retire the whole request cohort.
    request_state: Option<Arc<crate::retained_forward::request_state::PreparedRequestState>>,
}
pub(crate) enum ForwardError { Runtime(&'static str), Native(DataFlowError), Admission(String) }
impl ForwardError {
    pub(crate) fn into_native(self)->DataFlowError {match self {
        Self::Runtime(message)=>DataFlowError::Busy(message.into()),
        Self::Native(error)=>error,
        Self::Admission(message)=>DataFlowError::Quarantined(message),
    }}
    pub(crate) fn into_python(self)->PyErr {match self {
        Self::Runtime(message)=>PyRuntimeError::new_err(message),
        Self::Native(error)=>crate::client::error(error),
        Self::Admission(message)=>PyRuntimeError::new_err(message),
    }}
}
#[pyclass]
#[derive(Clone)]
pub struct NativeGrantBatch {grants:Vec<NativeGrant>,forward:Arc<Mutex<ForwardState>>,forward_changed:Arc<omni_native_runtime::io::Notify>}
impl NativeGrantBatch {
    pub(crate) fn same_forward_owner(&self,other:&Self)->bool {
        Arc::ptr_eq(&self.forward,&other.forward)
    }
    pub(crate) fn from_owned(grants:Vec<NativeGrant>)->Self {
        Self {grants,forward:Arc::new(Mutex::new(ForwardState::default())),forward_changed:Arc::new(omni_native_runtime::io::Notify::new())}
    }
    pub(crate) fn from_forward_owned(grants:Vec<NativeGrant>,private_producer:bool)->Self {
        let value=Self::from_owned(grants);
        value.forward.lock().private_producer=private_producer;
        value
    }
    pub(crate) fn attach_request_state(&self,request:&Arc<crate::retained_forward::request_state::PreparedRequestState>)->PyResult<()> {
        self.attach_request_state_owned(request).map_err(error)
    }
    pub(crate) fn attach_request_state_owned(&self,request:&Arc<crate::retained_forward::request_state::PreparedRequestState>)->NativeResult<()> {
        request.mount_if_open_owned(|| {
            let mut context=self.forward.lock();
            if context.closing {return Err(DataFlowError::Busy("forward completion is closing".into()));}
            match &context.request_state {
                Some(current) if Arc::ptr_eq(current,request)=>Ok(()),
                Some(_)=>Err(DataFlowError::Busy("activation batch belongs to another request projection".into())),
                None=>{context.request_state=Some(request.clone());Ok(())},
            }
        })
    }
    pub(crate) fn request_state(&self)->Option<Arc<crate::retained_forward::request_state::PreparedRequestState>> {
        self.forward.lock().request_state.clone()
    }
    pub(crate) fn detach_retired_request_state(&self,request:&Arc<crate::retained_forward::request_state::PreparedRequestState>)->PyResult<()> {
        self.detach_retired_request_state_owned(request).map_err(error)
    }
    pub(crate) fn detach_retired_request_state_owned(&self,request:&Arc<crate::retained_forward::request_state::PreparedRequestState>)->NativeResult<()> {
        if !request.is_retired() {return Err(DataFlowError::Busy("request projection has not retired".into()));}
        let removed={
            let mut context=self.forward.lock();
            match &context.request_state {
                Some(current) if Arc::ptr_eq(current,request)=>context.request_state.take(),
                Some(_)=>return Err(DataFlowError::Busy("activation batch belongs to another request projection".into())),
                None=>None,
            }
        };
        // In particular, Python numerical projections never die under this
        // context lock. Unknown/partial cohort retirement leaves the anchor.
        drop(removed);
        Ok(())
    }
    pub(crate) fn forward_recorded_native(&self)->bool {self.forward.lock().submitted}
    pub(crate) fn bind_forward_owned(&self,stream:Option<u64>,owner:Option<Py<PyAny>>)->NativeResult<()> {
        self.bind_forward_native(stream,owner).map_err(ForwardError::into_native)
    }
    fn check_forward_binding(&self,state:&ForwardState,stream:Option<u64>)->Result<(),ForwardError> {
        if state.closing {return Err(ForwardError::Runtime("forward completion is closing"));}
        if state.recording {return Err(ForwardError::Runtime("forward completion is being recorded"));}
        if state.submitted {return Err(ForwardError::Runtime("forward completion already recorded"));}
        if state.stream.is_some_and(|bound|bound!=stream) {
            return Err(ForwardError::Runtime("retained native page writer changed CUDA stream"));
        }
        // Batch metadata never replaces original access/retirement checks.
        for grant in &self.grants {
            grant.owner.check_pid_owned().map_err(ForwardError::Native)?;
            let original=grant.owner.state.lock();
            original.check_access_owned().map_err(ForwardError::Native)?;
            if original.closed || original.recorded {
                return Err(ForwardError::Native(DataFlowError::Busy("native grant no longer permits new views".into())));
            }
        }
        Ok(())
    }
    pub(crate) fn preflight_forward_bind_owned(&self,stream:Option<u64>)->NativeResult<()> {
        self.preflight_forward_bind_native(stream).map_err(ForwardError::into_native)
    }
    pub(crate) fn preflight_forward_bind_native(&self,stream:Option<u64>)->Result<(),ForwardError> {
        for grant in &self.grants {grant.owner.check_pid_owned().map_err(ForwardError::Native)?;}
        self.check_forward_binding(&self.forward.lock(),stream)
    }
    pub(crate) fn bind_forward_native(&self,stream:Option<u64>,owner:Option<Py<PyAny>>)->Result<(),ForwardError> {
        for grant in &self.grants {grant.owner.check_pid_owned().map_err(ForwardError::Native)?;}
        let retired={
            let mut state=self.forward.lock();
            self.check_forward_binding(&state,stream)?;
            state.stream=Some(stream);
            if owner.is_some() {std::mem::replace(&mut state.stream_owner,owner)}else{None}
        };
        // A stream wrapper can own Python data. Never drop it under a native lock.
        drop(retired);
        Ok(())
    }
    async fn close_grants_owned(&self)->Vec<DataFlowError> {
        omni_native_runtime::task::collect_bounded(self.grants.clone().into_iter().map(|grant|async move {
            grant.owner.check_pid_owned()?;
            if grant.owner.device.is_some() {grant.owner.wait_completion_owned(None).await?;}
            grant.owner.close_owned().await
        }),std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap()).await
            .into_iter().filter_map(Result::err).collect()
    }
    fn forward_close(&self)->Option<ForwardClose> {self.forward.lock().close.clone()}
    async fn observe_forward_close(close:ForwardClose,timeout:Option<f64>)->Vec<PyErr> {
        let observed=if let Some(timeout)=timeout {
            let timeout=match Duration::try_from_secs_f64(timeout) {Ok(value)=>value,
                Err(_)=>return vec![PyValueError::new_err("invalid native completion timeout")],};
            match omni_native_runtime::io::observe(async move {close.observe(true).await},Some(timeout)).await {
                Ok(Some(value))=>value,
                Ok(None)=>Err(std::io::Error::new(std::io::ErrorKind::TimedOut,"native event remains pending; grant is retained")),
                Err(error)=>Err(error),
            }
        }else{close.observe(true).await};
        match observed {
            Ok(Some(errors))=>errors.iter().map(crate::client::error_ref).collect(),
            Ok(None)=>vec![PyRuntimeError::new_err("forward close receipt has no completion")],
            Err(error)=>vec![crate::client::error(DataFlowError::Io(error))],
        }
    }
    pub(crate) async fn close_owned(&self)->Vec<PyErr> {
        self.close_native().await.into_iter().map(crate::sequence_cleanup::Failure::into_python).collect()
    }
    pub(crate) async fn close_native(&self)->Vec<crate::sequence_cleanup::Failure> {
        use crate::sequence_cleanup::Failure;
        for grant in &self.grants {
            if let Err(error)=grant.owner.check_pid_owned() {return vec![Failure::from(error)];}
        }
        // Atomically close submission admission before inspecting its receipt.
        // An accepted GPU record may still be visiting sibling grants: wait for
        // that entire attempt (including partial failures) before any close.
        // The metadata flag does not complete or replace a grant's real fence.
        let close=loop {
            let mut changed=Box::pin(self.forward_changed.notified());
            changed.as_mut().enable();
            let mut state=self.forward.lock_async().await;
            state.closing=true;
            if !state.recording {break state.close.clone();}
            drop(state);
            changed.await;
        };
        if let Some(close)=close {
            match close.observe(true).await {
                // Explicit terminal cleanup still visits the original grants
                // after a known submission error (e.g. a view was alive).
                // wait_forward_owned keeps that operation error cached; a
                // successful close is only proof of this actual cleanup.
                Ok(Some(_))=>{},
                Ok(None)=>return vec![Failure::from(DataFlowError::Quarantined("forward close receipt has no completion".into()))],
                Err(error)=>return vec![Failure::Group("forward close observation failed",vec![
                    Failure::from(DataFlowError::Io(error)),
                    Failure::from(DataFlowError::Quarantined("forward close physical outcome unavailable".into())),
                ])],
            }
        }
        self.close_grants_owned().await.into_iter().map(Failure::from).collect()
    }
    /// Submission is not physical completion. CPU completion submits the
    /// original close Future on the existing native task runtime, never block_on
    /// on the business thread. The original terminal/wait must join its receipt
    /// before any dependent claim/slot can be reused. Cancellation drops only
    /// the observer; the accepted Future retains this batch's original grants.
    pub(crate) fn record_forward_native(&self,stream:Option<u64>,fallback_stream:Option<u64>,async_completion:bool)->Vec<ForwardError> {
        let host=self.grants.iter().all(|grant|grant.owner.device.is_none());
        let selected={
            let mut state=self.forward.lock();
            if state.closing {return vec![ForwardError::Runtime("forward completion is closing")];}
            if state.recording || state.submitted {
                return vec![ForwardError::Runtime("forward completion already recorded")];
            }
            let selected=if host {None}else{stream.or(state.stream.flatten()).or(fallback_stream)};
            if !host && state.stream.is_some_and(|bound|bound!=selected) {
                return vec![ForwardError::Runtime("native page completion changed CUDA stream")];
            }
            if host {
                let batch=self.clone();
                let pending=match omni_native_runtime::task::submit_owned(async move {Arc::new(batch.close_grants_owned().await)}) {
                    Ok(pending)=>pending,Err(error)=>return vec![ForwardError::Admission(error.into())],
                };
                state.close=Some(ForwardClose::new(pending));
                state.submitted=true;
                return vec![];
            }
            let Some(stream)=selected else {return vec![ForwardError::Runtime("native CUDA completion requires a compute stream")];};
            state.recording=true;
            stream
        };
        let errors=self.grants.iter().filter_map(|grant| {
            if let Err(error)=grant.record_owned(selected) {return Some(ForwardError::Native(error));}
            if async_completion {
                if let Err(error)=grant.completions.submit(grant.owner.clone()) {return Some(ForwardError::Admission(error));}
            }
            None
        }).collect::<Vec<_>>();
        let mut state=self.forward.lock();
        state.recording=false;
        if errors.is_empty() {state.submitted=true;}
        drop(state);
        self.forward_changed.notify_waiters();
        errors
    }
    pub(crate) async fn wait_forward_owned(&self,timeout:Option<f64>)->Vec<PyErr> {
        let (submitted,close)={let state=self.forward.lock_async().await;(state.submitted,state.close.clone())};
        if !submitted {return vec![PyRuntimeError::new_err("forward has no recorded completion")];}
        if let Some(close)=close {return Self::observe_forward_close(close,timeout).await;}
        omni_native_runtime::task::collect_bounded(self.grants.clone().into_iter().map(|grant|async move {
            grant.owner.check_pid()?;grant.owner.wait_completion(timeout).await
        }),std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap()).await
            .into_iter().filter_map(Result::err).collect()
    }
    pub(crate) fn new(py:Python<'_>,grants:Vec<Py<NativeGrant>>)->PyResult<Self> {
        let grants=grants.iter().map(|grant|grant.borrow(py).clone()).collect::<Vec<_>>();
        for grant in &grants {grant.owner.check_pid()?;}
        Ok(Self::from_owned(grants))
    }
    fn complete_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        close:bool,timeout:Option<f64>)->PyResult<Py<PyAny>> {
        if timeout.is_some_and(|v|!v.is_finite() || v<0.0) {return Err(PyValueError::new_err("invalid native completion timeout"));}
        let owners=self.grants.iter().map(|grant|grant.owner.clone()).collect::<Vec<_>>();
        for owner in &owners {owner.check_pid()?;}
        let batch=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            if close {return Ok::<_,PyErr>(batch.close_owned().await);}
            let close_receipt={batch.forward.lock_async().await.close.clone()};
            if let Some(close)=close_receipt {return Ok(Self::observe_forward_close(close,timeout).await);}
            let Some(limit)=std::num::NonZeroUsize::new(owners.len()) else {return Ok::<_,PyErr>(vec![]);};
            // Poll all original owners; no sibling failure can skip a physical fence.
            let results=omni_native_runtime::task::collect_bounded(owners.into_iter().map(|owner|async move {
                owner.wait_completion(timeout).await
            }),limit).await;
            Ok(results.into_iter().filter_map(Result::err).collect::<Vec<_>>())
        },|errors,py|Ok(errors.into_iter().map(|error|error.into_value(py).into_any()).collect::<Vec<_>>()
            .into_pyobject(py)?.into_any().unbind()),|error|error,||Ok(()))
    }
    fn run(&self,py:Python<'_>,operation:impl Fn(&NativeGrant)->PyResult<()> + Sync)->Vec<Py<PyAny>> {
        let errors=py.without_gil(||self.grants.iter().filter_map(|grant| {
            grant.owner.check_pid().and_then(|_|operation(grant)).err()
        }).collect::<Vec<_>>());
        errors.into_iter().map(|error|error.into_value(py).into_any()).collect()
    }
}
#[pymethods]
impl NativeGrantBatch {
    /// True after accepting completion submission, not after physical drain.
    #[getter]
    fn forward_recorded(&self,py:Python<'_>)->bool {
        omni_native_runtime::bindings::python::with_native_state(&self.forward,py,|state|state.submitted)
    }
    #[pyo3(signature=(stream=None,owner=None))]
    fn bind_forward_stream(&self,py:Python<'_>,stream:Option<u64>,owner:Option<Py<PyAny>>)->PyResult<()> {
        py.without_gil(||self.bind_forward_native(stream,owner)).map_err(ForwardError::into_python)
    }
    #[pyo3(signature=(stream=None,fallback_stream=None,async_completion=false))]
    fn record_forward_completion(&self,py:Python<'_>,stream:Option<u64>,fallback_stream:Option<u64>,async_completion:bool)->Vec<Py<PyAny>> {
        py.without_gil(||self.record_forward_native(stream,fallback_stream,async_completion))
            .into_iter().map(|error|error.into_python().into_value(py).into_any()).collect()
    }
    pub(crate) fn check_forward_private(&self,py:Python<'_>)->PyResult<()> {
        let flags=omni_native_runtime::bindings::python::with_native_state(&self.forward,py,|state|(state.submitted,state.private_producer));
        if !flags.0 {return Err(PyRuntimeError::new_err("private forward has no completion"));}
        if !flags.1 {return Err(PyRuntimeError::new_err("imported worker grants cannot retire controller producers"));}
        Ok(())
    }
    fn observe_forward_submission_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let batch=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            let close={batch.forward.lock_async().await.close.clone()};
            if let Some(close)=close {Ok::<_,PyErr>(Self::observe_forward_close(close,None).await)}else{Ok(vec![])}
        },|errors,py|Ok(errors.into_iter().map(|error|error.into_value(py).into_any()).collect::<Vec<_>>()
            .into_pyobject(py)?.into_any().unbind()),|error|error,||Ok(()))
    }
    #[pyo3(signature=(event_loop,port,timeout=None))]
    fn wait_forward_completion_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,timeout:Option<f64>)->PyResult<Py<PyAny>> {
        if timeout.is_some_and(|v|!v.is_finite() || v<0.0) {return Err(PyValueError::new_err("invalid native completion timeout"));}
        let batch=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {Ok::<_,PyErr>(batch.wait_forward_owned(timeout).await)},
            |errors,py|Ok(errors.into_iter().map(|error|error.into_value(py).into_any()).collect::<Vec<_>>()
                .into_pyobject(py)?.into_any().unbind()),|error|error,||Ok(()))
    }
    fn poll_forward(&self,py:Python<'_>)->PyResult<bool> {
        if !self.forward_recorded(py) {return Ok(false);}
        if let Some(close)=self.forward_close() {
            // observe(false) probes local Receipt state with try_lock; its
            // Promise readiness check uses a short local mutex. It never waits
            // for IO. The real close remains the independently owned Future.
            return py.without_gil(||match omni_native_runtime::task::block_on(close.observe(false)) {
                Ok(None)=>Ok(false),Ok(Some(errors)) if errors.is_empty()=>Ok(true),
                Ok(Some(errors))=>Err(crate::client::error_ref(&errors[0])),
                Err(error)=>Err(crate::client::error(DataFlowError::Io(error))),
            });
        }
        self.poll(py)
    }
    #[getter]
    fn grants(&self)->Vec<NativeGrant> {self.grants.clone()}
    fn close_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        self.complete_async(py,event_loop,port,true,None)
    }
    #[pyo3(signature=(event_loop,port,timeout=None))]
    fn wait_completion_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,timeout:Option<f64>)->PyResult<Py<PyAny>> {
        self.complete_async(py,event_loop,port,false,timeout)
    }
    fn authorize(&self,py:Python<'_>)->Vec<Py<PyAny>> {
        self.run(py,|grant|grant.authorize_native())
    }
    #[pyo3(signature=(stream,async_completion=false))]
    fn record_completion(&self,py:Python<'_>,stream:u64,async_completion:bool)->Vec<Py<PyAny>> {
        self.run(py,|grant| {
            grant.record_native(stream)?;
            if async_completion {grant.completions.submit(grant.owner.clone()).map_err(PyRuntimeError::new_err)?;}
            Ok(())
        })
    }
    fn close(&self,py:Python<'_>)->Vec<Py<PyAny>> {
        self.run(py,|grant|omni_native_runtime::task::block_on(grant.owner.close()))
    }
    #[pyo3(signature=(timeout=None))]
    fn wait_completion(&self,py:Python<'_>,timeout:Option<f64>)->PyResult<Vec<Py<PyAny>>> {
        if timeout.is_some_and(|v|!v.is_finite() || v<0.0) {return Err(PyValueError::new_err("invalid native completion timeout"));}
        Ok(self.run(py,|grant|omni_native_runtime::task::block_on(grant.owner.wait_completion(timeout))))
    }
    fn poll(&self,py:Python<'_>)->PyResult<bool> {
        py.without_gil(|| {
            let mut ready=true;
            for grant in &self.grants {grant.owner.check_pid()?;ready &= grant.poll_native()?;}
            Ok(ready)
        })
    }
}

impl NativeGrant {
    pub(crate) async fn wait_native(&self,timeout:Option<f64>)->PyResult<()> {
        self.owner.check_pid()?;self.owner.wait_completion(timeout).await
    }
    pub(crate) fn authorize_native(&self)->PyResult<()> { self.authorize_owned().map_err(error) }
    pub(crate) fn authorize_owned(&self)->NativeResult<()> {
        self.owner.check_pid_owned()?;
        let mut state=self.owner.state.lock();
        state.check_export_owned()?;if state.closed || state.recorded {return Err(DataFlowError::Busy("native grant no longer permits pool access".into()));}
        unsafe {match state.backend.as_mut().unwrap() {
            Backend::Host(grant)=>{grant.views()?;},
            Backend::DeviceRead(grant)=>{grant.views()?;},
            Backend::DeviceWrite(grant)=>{grant.views()?;},
        }};
        Ok(())
    }
    pub(crate) fn record_completed_compute(&self,proof:&omni_flow_data_flow_v2::memory::ComputeStreamProof)->PyResult<()> {
        self.record_completed_compute_owned(proof).map_err(error)
    }
    pub(crate) fn record_completed_compute_owned(&self,proof:&omni_flow_data_flow_v2::memory::ComputeStreamProof)->NativeResult<()> {
        if self.owner.device!=Some(proof.ordinal()) {return Err(DataFlowError::Invalid("compute completion proof belongs to another device".into()));}
        self.record_owned(proof.stream())
    }
    pub(crate) fn record_native(&self,stream:u64)->PyResult<()> { self.record_owned(stream).map_err(error) }
    pub(crate) fn submit_recorded_completion(&self)->PyResult<()> {
        self.completions.submit(self.owner.clone()).map_err(PyRuntimeError::new_err)
    }
    pub(crate) fn record_owned(&self,stream:u64)->NativeResult<()> {
        self.owner.check_pid_owned()?;
            let mut state=self.owner.state.lock();
            state.check_access_owned()?;if state.closed || state.recorded {return Err(DataFlowError::Busy("native completion can only be recorded once".into()));}
            if self.owner.views.load(Ordering::Acquire)!=0 {return Err(DataFlowError::Busy("drop all tensor views before recording native completion".into()));}
            if stream>usize::MAX as u64 {return Err(DataFlowError::Invalid("CUDA stream value exceeds pointer width".into()));}
            let stream=stream as usize as *mut c_void;
            unsafe {match state.backend.as_mut().unwrap() {
                Backend::Host(_)=>return Err(DataFlowError::Invalid("CPU grants use close after all synchronous users join".into())),
                Backend::DeviceRead(grant)=>grant.record_completion(stream)?,
                Backend::DeviceWrite(grant)=>grant.record_completion(stream)?,
            }};
            state.recorded=true;Ok(())
    }
    pub(crate) fn poll_native(&self)->PyResult<bool> {
            let mut state=self.owner.state.lock();
            state.check_copy()?;if state.closed {return Ok(true);}
            let outcome=match state.backend.as_mut().unwrap() {
                Backend::Host(_)=>return Ok(false),
                Backend::DeviceRead(grant)=>grant.poll(),
                Backend::DeviceWrite(grant)=>grant.poll(),
            };
            match outcome {Poll::Pending=>Ok(false),Poll::Ready(result)=> {
                result.map_err(error)?;state.closed=true;state.backend.take();Ok(true)
            }}
    }
}

#[cfg(test)]
mod forward_state_tests {
    use super::*;
    use std::{future::Future, task::{Context,Wake,Waker}};
    struct Noop;
    impl Wake for Noop {fn wake(self:Arc<Self>) {}}

    #[derive(serde::Deserialize)]
    struct ActualFixture {socket:String, capabilities:Vec<String>, host:bool, ordinal:u32}

    // A separate driver owns the actual producers/parents through this binary's
    // exit, then retires them and checks MM reserved/quarantine counters. These
    // tests attach the real exported capabilities; no mocked backend or lease.
    fn actual_batch(host:bool)->NativeGrantBatch {
        pyo3::prepare_freethreaded_python();
        let path=std::env::var("OMNI_FLOW_ACTIVATION_BATCH_FIXTURE").expect("actual fixture manifest required");
        let fixture:ActualFixture=serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(fixture.host,host);
        assert_eq!(fixture.capabilities.len(),2);
        let client=Arc::new(RpcClient::connect(Path::new(&fixture.socket),Default::default()).unwrap());
        let attach=crate::forward::Attach::new(client,Arc::default(),fixture.ordinal,host);
        let mut grants=Vec::new();
        for caps in fixture.capabilities {
            let selected=crate::forward::select(serde_json::from_str(&caps).unwrap(),Some(0)).unwrap();
            for grant in omni_native_runtime::task::block_on(attach.selected(selected)) {
                let grant=grant.unwrap();grant.authorize_owned().unwrap();grants.push(grant);
            }
        }
        assert_eq!(grants.len(),2);
        NativeGrantBatch::from_forward_owned(grants,false)
    }

    fn assert_physically_closed(batch:&NativeGrantBatch) {
        for grant in &batch.grants {assert!(grant.owner.state.lock().closed);}
        // This proves imported grant completion only. The fixture driver must
        // still retire original producers/parents and check actual MM health.
    }

    // These exercise shared batch coordination metadata only. Empty batches
    // are not evidence for real grant IO, cancellation or a physical fence.
    #[test]
    fn clones_share_stream_binding_and_changed_stream_is_rejected() {
        let batch=NativeGrantBatch::from_owned(vec![]);
        let observer=batch.clone();
        assert!(Arc::ptr_eq(&batch.forward,&observer.forward));
        assert!(batch.bind_forward_native(None,None).is_ok());
        assert!(observer.bind_forward_native(None,None).is_ok());
        assert!(matches!(observer.bind_forward_native(Some(7),None),
            Err(ForwardError::Runtime("retained native page writer changed CUDA stream"))));
        assert_eq!(batch.forward.lock().stream,Some(None));
    }

    #[test]
    fn accepted_cpu_submission_is_shared_and_duplicate_record_is_rejected() {
        let batch=NativeGrantBatch::from_owned(vec![]);
        let observer=batch.clone();
        assert!(!observer.forward_recorded_native());
        assert!(batch.record_forward_native(None,None,false).is_empty());
        assert!(observer.forward_recorded_native());
        assert!(matches!(observer.record_forward_native(None,None,false).as_slice(),
            [ForwardError::Runtime("forward completion already recorded")]));
        assert!(matches!(observer.bind_forward_native(None,None),
            Err(ForwardError::Runtime("forward completion already recorded"))));
        let close=batch.forward_close().expect("accepted CPU close owns a receipt");
        assert!(omni_native_runtime::task::block_on(close.observe(true)).unwrap().unwrap().is_empty());
    }

    #[test]
    #[ignore="requires original Host MM fixture and exclusive test token"]
    fn actual_cpu_submission_outlives_cancelled_observer_and_terminal_close() {
        let batch=actual_batch(true);
        let original=batch.grants[0].owner.state.lock();
        assert!(batch.record_forward_native(None,None,false).is_empty());
        let waker=Waker::from(Arc::new(Noop));let mut cx=Context::from_waker(&waker);
        let mut observer=Box::pin(batch.close_owned());
        assert!(observer.as_mut().poll(&mut cx).is_pending());
        assert!(batch.forward.lock().closing);
        assert!(batch.forward_recorded_native());
        assert!(matches!(batch.record_forward_native(None,None,false).as_slice(),
            [ForwardError::Runtime("forward completion is closing")]));
        drop(observer); // Only this observer is cancelled; accepted close owns grants.
        assert!(!original.closed);
        drop(original);
        assert!(omni_native_runtime::task::block_on(batch.wait_forward_owned(None)).is_empty());
        assert!(omni_native_runtime::task::block_on(batch.close_owned()).is_empty());
        assert_physically_closed(&batch);
    }

    #[test]
    #[ignore="requires original Host MM fixture and exclusive test token"]
    fn actual_terminal_close_seals_admission_before_any_cpu_submission() {
        let batch=actual_batch(true);
        let original=batch.grants[0].owner.state.lock();
        let waker=Waker::from(Arc::new(Noop));let mut cx=Context::from_waker(&waker);
        let mut close=Box::pin(batch.close_owned());
        assert!(close.as_mut().poll(&mut cx).is_pending());
        assert!(batch.forward.lock().closing);
        assert!(!batch.forward_recorded_native());
        assert!(matches!(batch.record_forward_native(None,None,false).as_slice(),
            [ForwardError::Runtime("forward completion is closing")]));
        drop(original);
        assert!(omni_native_runtime::task::block_on(close).is_empty());
        assert_physically_closed(&batch);
    }

    #[test]
    #[ignore="requires original Host MM fixture and exclusive test token"]
    fn actual_cpu_failed_submission_keeps_error_and_allows_original_terminal_cleanup() {
        let batch=actual_batch(true);
        let view=Python::with_gil(|py|batch.grants[1].dlpack(py,0,"{\"dtype\":\"u8\",\"shape\":[1]}").unwrap());
        assert!(batch.record_forward_native(None,None,false).is_empty());
        assert!(batch.forward_recorded_native(),"submission is distinct from physical success");
        let errors=omni_native_runtime::task::block_on(batch.wait_forward_owned(None));
        assert_eq!(errors.len(),1);
        assert!(!batch.grants[1].owner.state.lock().closed);
        Python::with_gil(|_|drop(view));
        assert!(omni_native_runtime::task::block_on(batch.close_owned()).is_empty());
        assert_physically_closed(&batch);
        assert_eq!(omni_native_runtime::task::block_on(batch.wait_forward_owned(None)).len(),1,
            "successful actual cleanup cannot erase the original submission error");
    }

    #[test]
    #[ignore="requires original mapped Host MM fixture and exclusive test token"]
    fn actual_host_borrow_seals_raw_alias_exports_and_preserves_live_view_failure() {
        let batch=actual_batch(true);
        let grant=batch.grants[1].clone();
        let view=Python::with_gil(|py|grant.dlpack(py,0,"{\"dtype\":\"u8\",\"shape\":[1]}").unwrap());
        assert_eq!(grant.owner.views.load(Ordering::Acquire),1);
        assert!(matches!(omni_native_runtime::task::block_on(grant.seal_host_compute_borrow_and_wait_owned()),
            Err(DataFlowError::Busy(message)) if message=="checkpoint requires all temporary tensor views dropped"));
        assert!(grant.owner.state.lock().checkpoint_exports_closed);
        Python::with_gil(|py|assert!(grant.dlpack(py,0,"{\"dtype\":\"u8\",\"shape\":[1]}").is_err()));
        assert!(grant.authorize_owned().is_err());
        assert!(grant.reserve_copy().is_err());
        assert!(grant.begin_retained_compute_owned().is_err(),"an escaped old view cannot authorize another borrow");
        Python::with_gil(|_|drop(view));
        assert!(omni_native_runtime::task::block_on(grant.seal_host_compute_borrow_and_wait_owned()).is_ok());
        // This only checks the original grant transition. Production reopening
        // must run under Registry's already accepted exclusive claim; its
        // integration fixture separately proves busy/retiring admission.
        assert!(grant.begin_retained_compute_owned().is_ok());
        let view=Python::with_gil(|py|grant.dlpack(py,0,"{\"dtype\":\"u8\",\"shape\":[1]}").unwrap());
        Python::with_gil(|_|drop(view));
        assert!(omni_native_runtime::task::block_on(grant.seal_host_compute_borrow_and_wait_owned()).is_ok());
        assert!(omni_native_runtime::task::block_on(batch.close_owned()).is_empty());
        assert_physically_closed(&batch);
    }

    #[test]
    #[ignore="requires original CUDA MM fixture and exclusive GPU/test token"]
    fn actual_partial_gpu_record_retains_original_grants_and_errors() {
        let batch=actual_batch(false);
        batch.bind_forward_native(Some(0),None).ok().unwrap();
        let view=Python::with_gil(|py|batch.grants[1].dlpack(py,0,"{\"dtype\":\"u8\",\"shape\":[1]}").unwrap());
        let errors=batch.record_forward_native(Some(0),None,false);
        assert_eq!(errors.len(),1);
        assert!(matches!(&errors[0],ForwardError::Native(DataFlowError::Busy(message))
            if message=="drop all tensor views before recording native completion"));
        assert!(batch.grants[0].owner.state.lock().recorded);
        assert!(!batch.grants[1].owner.state.lock().recorded);
        assert!(!batch.forward_recorded_native(),"partial record is not an accepted full completion");
        assert!(!omni_native_runtime::task::block_on(batch.close_owned()).is_empty());
        Python::with_gil(|_|drop(view));
        // The failed operation cannot reopen admission or erase its partial
        // result. Original low-level owner cleanup can establish the missing
        // real event, after which terminal close joins both actual grants.
        batch.grants[1].record_owned(0).unwrap();
        assert!(omni_native_runtime::task::block_on(batch.close_owned()).is_empty());
        assert!(!batch.forward_recorded_native());
        assert_physically_closed(&batch);
    }

    #[test]
    #[ignore="requires original CUDA MM fixture and exclusive GPU/test token"]
    fn actual_terminal_close_waits_for_every_in_progress_gpu_record() {
        let batch=actual_batch(false);
        let second=batch.grants[1].owner.state.lock();
        let recording=batch.clone();
        let thread=std::thread::spawn(move ||recording.record_forward_native(Some(0),None,false));
        let deadline=std::time::Instant::now()+Duration::from_secs(5);
        while !batch.grants[0].owner.state.lock().recorded {
            assert!(std::time::Instant::now()<deadline,"first real event was not recorded");
            std::thread::yield_now();
        }
        let waker=Waker::from(Arc::new(Noop));let mut cx=Context::from_waker(&waker);
        let mut close=Box::pin(batch.close_owned());
        assert!(close.as_mut().poll(&mut cx).is_pending());
        assert!(batch.forward.lock().closing);
        assert!(batch.forward.lock().recording);
        assert!(!batch.grants[0].owner.state.lock().closed,
            "terminal cleanup must wait for the whole original record attempt");
        drop(second);
        assert!(thread.join().unwrap().is_empty());
        assert!(omni_native_runtime::task::block_on(close).is_empty());
        assert_physically_closed(&batch);
    }
}

impl NativeGrant {
    pub(crate) fn prepare_checkpoints_native(&self)->PyResult<()> { self.prepare_checkpoints_owned().map_err(error) }
    pub(crate) fn prepare_checkpoints_owned(&self)->NativeResult<()> {
        self.owner.check_pid_owned()?;
        let mut state=self.owner.state.lock();
        state.check_access_owned()?;if state.closed || state.recorded {return Err(DataFlowError::Busy("workspace grant already closed".into()));}
        match state.backend.as_mut().unwrap() {
            Backend::DeviceWrite(grant)=>grant.prepare_checkpoints(),
            Backend::Host(_)=>Ok(()),
            _=>Err(DataFlowError::Invalid("workspace requires original private producer ownership".into())),
        }
    }
    pub(crate) async fn complete_recorded(&self,host:bool)->PyResult<()> { self.complete_recorded_owned(host).await.map_err(error) }
    pub(crate) async fn complete_recorded_owned(&self,host:bool)->NativeResult<()> {
        self.owner.check_pid_owned()?;
        if host {self.owner.close_owned().await}else{self.owner.wait_completion_owned(None).await}
    }
    pub(crate) async fn retire_retained(&self,host:bool,stream:u64)->PyResult<()> { self.retire_retained_owned(host,stream).await.map_err(error) }
    pub(crate) async fn retire_retained_owned(&self,host:bool,stream:u64)->NativeResult<()> {
        self.owner.check_pid_owned()?;
        if host {return self.owner.close_owned().await;}
        let needs_record={let state=self.owner.state.lock();!state.closed && !state.recorded};
        if needs_record {
            // An allocated workspace may fail before its first numerical use.
            // Establish the original IPC access before recording its terminal
            // event; this neither exports a view nor starts numerical work.
            self.authorize_owned()?;
            self.record_owned(stream)?;
        }
        self.owner.wait_completion_owned(None).await
    }
}

impl NativeGrant {
    /// Reopen only while the original Registry has accepted the next exclusive
    /// compute claim. This is a local original-owner access transition, not IO
    /// completion. A failed/Unknown borrow is never reopened by ordinary Drop.
    pub(crate) fn begin_retained_compute_owned(&self)->NativeResult<()> {
        self.owner.check_pid_owned()?;
        if self.owner.device.is_some() {return Ok(());}
        let mut state=self.owner.state.lock();
        state.check_access_owned()?;
        if state.closed || state.recorded {return Err(DataFlowError::Busy("checkpoint requires an open retained grant".into()));}
        if state.checkpoint_exports_closed && self.owner.views.load(Ordering::Acquire)!=0 {
            return Err(DataFlowError::Busy("checkpoint requires all temporary tensor views dropped".into()));
        }
        state.checkpoint_exports_closed=false;
        Ok(())
    }
    /// End a Host compute borrow before releasing its original exclusion. All
    /// aliases use this same grant state: sealing and testing live views under
    /// its export lock prevents a new DLPack/copy export between check/release.
    /// CPU work has returned; this does not close the retained grant or ACK its
    /// terminal MM lifetime. Only the next accepted native claim can reopen it.
    pub(crate) async fn seal_host_compute_borrow_and_wait_owned(&self)->NativeResult<()> {
        self.owner.check_pid_owned()?;
        let mut state=self.owner.state.lock_async().await;
        if !matches!(state.backend.as_ref(),Some(Backend::Host(_))) {
            return Err(DataFlowError::Invalid("Host checkpoint requires a retained native Host grant".into()));
        }
        state.checkpoint_exports_closed=true;
        state.check_access_owned()?;
        if state.closed || state.recorded {return Err(DataFlowError::Busy("checkpoint requires an open retained grant".into()));}
        if self.owner.views.load(Ordering::Acquire)!=0 {
            return Err(DataFlowError::Busy("checkpoint requires all temporary tensor views dropped".into()));
        }
        Ok(())
    }
    pub(crate) fn record_checkpoint_native(&self, stream: u64) -> PyResult<()> {self.record_checkpoint_owned(stream).map_err(error)}
    pub(crate) fn record_checkpoint_owned(&self, stream: u64) -> NativeResult<()> {
        self.owner.check_pid_owned()?;
        let mut state = self.owner.state.lock();
        state.check_access_owned()?;if state.closed || state.recorded {
            return Err(DataFlowError::Busy("checkpoint requires an open retained grant".into()));
        }
        if self.owner.views.load(Ordering::Acquire) != 0 {
            return Err(DataFlowError::Busy("checkpoint requires all temporary tensor views dropped".into()));
        }
        if stream > usize::MAX as u64 {
            return Err(DataFlowError::Invalid("CUDA stream value exceeds pointer width".into()));
        }
        match state.backend.as_mut().unwrap() {
            Backend::DeviceWrite(grant) => unsafe { grant.record_checkpoint(stream as *mut c_void) },
            Backend::Host(_) => Ok(()),
            _ => Err(DataFlowError::Invalid("checkpoint requires a retained native writer".into())),
        }
    }
    pub(crate) async fn wait_checkpoint_native(&self, host: bool) -> PyResult<()> {self.wait_checkpoint_owned(host).await.map_err(error)}
    pub(crate) async fn wait_checkpoint_owned(&self, host: bool) -> NativeResult<()> {
        self.owner.check_pid_owned()?;
        if host {
            // CPU computation is synchronous, but its DLPack aliases must have
            // disappeared before releasing retained exclusion. This checks the
            // original grant without closing it or acknowledging its terminal
            // lifetime; Unknown keeps that same owner sealed and retained.
            let state=self.owner.state.lock_async().await;
            state.check_access_owned()?;
            if state.closed || state.recorded {return Err(DataFlowError::Busy("checkpoint requires an open retained grant".into()));}
            if self.owner.views.load(Ordering::Acquire)!=0 {
                return Err(DataFlowError::Busy("checkpoint requires all temporary tensor views dropped".into()));
            }
            return match state.backend.as_ref().unwrap() {
                Backend::Host(_)=>Ok(()),
                _=>Err(DataFlowError::Invalid("Host checkpoint requires a retained native Host grant".into())),
            };
        }
        self.owner.wait_checkpoint_owned().await
    }
}
