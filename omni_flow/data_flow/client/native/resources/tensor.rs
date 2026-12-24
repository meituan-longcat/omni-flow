//! DLPack owns a mapping reference, never a separate allocation. Tensor
//! destruction releases that reference but does not invent a device fence.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::client::{Client,error};
use omni_flow_data_flow_v2::{sdk::NativePool,service::protocol::PoolAttach,tmp_param::TensorSpec,weight_share::Dtype};
use omni_native_runtime::io::StateMutex;
use pyo3::{prelude::*,exceptions::{PyValueError,PyRuntimeError},ffi};
use std::{ffi::c_void,sync::{Arc,atomic::{AtomicBool,AtomicUsize,Ordering}},time::Duration};

struct MappingState {pool:StateMutex<NativePool>,views:AtomicUsize,retiring:AtomicBool,pid:u32,owner:omni_flow_data_flow_v2::lifecycle::OwnerToken,request:u64,operation:u64,joined:AtomicBool,_client:Arc<omni_flow_data_flow_v2::sdk::RpcClient>}
pub(crate) trait TensorOwner:Send+Sync {fn retain_view(&self);fn release_view(self:Arc<Self>);}
impl TensorOwner for MappingState {
    fn retain_view(&self){self.views.fetch_add(1,Ordering::AcqRel);}
    fn release_view(self:Arc<Self>){
        if self.views.fetch_sub(1,Ordering::AcqRel)==1 && self.retiring.load(Ordering::Acquire) && self.pid==std::process::id() {
            // Explicit retirement requested this final, real device fence.
            // Failure remains Unknown in NativePool; never fabricate D.
            // DLPack deletion may run with the GIL held. The native owner
            // survives until its real fence and MM acknowledgement complete.
            omni_native_runtime::task::Task::spawn_background(async move {
                let _=self.close_and_join().await;
            });
        }
    }
}
impl MappingState {
    async fn close_and_join(&self)->omni_flow_data_flow_v2::types::Result<()> {
        let mut pool=self.pool.lock_async().await;
        if self.joined.load(Ordering::Acquire) {return Ok(());}
        unsafe {pool.close_async(true).await?;}
        // Sending D proves importer completion, but the MM may still own the
        // pool grant until its native watcher consumes that byte. Join the
        // original mapping operation before exposing close completion.
        match omni_flow_data_flow_v2::sdk::wait_operation_async(
            &self._client,self.owner,self.request,self.operation).await {
            Ok(result) if result["state"].as_str()==Some("pool_closed")=>{},
            // The reducer exposes Cancelled only after the mapping's physical
            // grant has drained. Request cancellation alone remains pending.
            Err(omni_flow_data_flow_v2::DataFlowError::Cancelled)=>{},
            Err(omni_flow_data_flow_v2::DataFlowError::Stale(_))=>{
                // Final model teardown can retire the operation projection.
                // Only its original request's physical retirement ledger may
                // replace that receipt; a stale error alone proves nothing.
                self._client.wait_request_release_async(self.owner,self.request).await?;
            },
            Err(error)=>return Err(error),
            Ok(_)=>return Err(omni_flow_data_flow_v2::DataFlowError::Invalid("pool close lacks original mapping completion".into())),
        }
        self.joined.store(true,Ordering::Release);Ok(())
    }
}
#[pyclass(name="MappedPool")]
#[derive(Clone)]
pub struct MappedPool {state:Arc<MappingState>}
impl MappedPool {
    pub(crate) fn owns_client(&self,client:&Arc<omni_flow_data_flow_v2::sdk::RpcClient>)->bool {Arc::ptr_eq(&self.state._client,client)}
    pub(crate) async fn wait_model_completion(&self,streams:&std::collections::BTreeMap<u32,u64>)->omni_flow_data_flow_v2::types::Result<()> {
        self.state._client.owner()?;
        let mut pool=self.state.pool.lock_async().await;
        // Retirement may already have joined this exact mapping operation.
        // Check under the same lock as close_and_join; a local closed flag or
        // a Stale error alone is not a substitute for physical completion.
        if self.state.joined.load(Ordering::Acquire) {return Ok(());}
        let stream=pool.device().and_then(|device|streams.get(&device).copied());
        pool.wait_stream_completion(stream).await
    }
    pub(crate) async fn bytes_owned(&self)->omni_flow_data_flow_v2::types::Result<usize> {
        self.state._client.owner()?;Ok(self.state.pool.lock_async().await.bytes())
    }
    pub(crate) fn bytes_value(&self,py:Python<'_>)->PyResult<usize> {self.state._client.owner().map_err(error)?;Ok(omni_native_runtime::bindings::python::with_native_state(&self.state.pool,py,|pool|pool.bytes()))}
}
    pub(crate) async fn map_pool_owned(client:Arc<omni_flow_data_flow_v2::sdk::RpcClient>,request:u64,operation:u64,pool:String,ordinal:u32)->omni_flow_data_flow_v2::types::Result<MappedPool> {
        let owner=client.owner()?;
        client.call_async(serde_json::json!({"method":"transfer","request":{"operation":"submit_pool_mappings","owner":owner,"request":request,"mappings":[{"operation":operation,"pool":pool}]}})).await?;
        attach_pool_owned(client,PoolAttach {owner,request,operation,pool},ordinal).await
    }
    /// Import an original startup owner's single mapping operation. The native
    /// export is single-use; this does not register backing or allocate slots.
    pub(crate) async fn attach_pool_owned(client:Arc<omni_flow_data_flow_v2::sdk::RpcClient>,
        attach:PoolAttach,ordinal:u32)->omni_flow_data_flow_v2::types::Result<MappedPool> {
        let local=client.owner()?;
        if attach.owner.epoch!=local.epoch || attach.owner.id==0 || attach.request==0 || attach.operation==0 || attach.pool.is_empty() {
            return Err(omni_flow_data_flow_v2::DataFlowError::Invalid("pool mapping capability identity".into()));
        }
        let mapped=unsafe {NativePool::attach_async(client.socket(),&attach,ordinal,Duration::from_secs(30)).await?};
        Ok(MappedPool {state:Arc::new(MappingState {pool:StateMutex::new(mapped),views:AtomicUsize::new(0),retiring:AtomicBool::new(false),pid:std::process::id(),owner:attach.owner,request:attach.request,operation:attach.operation,joined:AtomicBool::new(false),_client:client})})
    }
    pub(crate) fn map_pool(client:&Client,py:Python<'_>,request:u64,operation:u64,pool:String,ordinal:u32)->PyResult<MappedPool> {
        py.without_gil(||omni_native_runtime::task::block_on(map_pool_owned(client.inner.clone(),request,operation,pool,ordinal))).map_err(error)
    }
#[pymethods]
impl MappedPool {
    #[getter] fn bytes(&self,py:Python<'_>)->PyResult<usize> {self.bytes_value(py)}
    #[getter] fn page_bytes(&self,py:Python<'_>)->PyResult<usize> {self.state._client.owner().map_err(error)?;Ok(omni_native_runtime::bindings::python::with_native_state(&self.state.pool,py,|pool|pool.page_bytes()))}
    #[getter] fn live_views(&self)->usize {self.state.views.load(Ordering::Acquire)}
    /// Trusted framework integration only. A mapping is not a request slot
    /// grant. Every actual model access must have a current native grant.
    pub(crate) fn dlpack(&self,py:Python<'_>,spec_json:&str)->PyResult<Py<PyAny>> {
        self.state._client.owner().map_err(error)?;
        let spec:TensorSpec=serde_json::from_str(spec_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let tensor=omni_native_runtime::bindings::python::with_native_state(&self.state.pool,py,|pool| {
        if self.state.retiring.load(Ordering::Acquire) {return Err(PyRuntimeError::new_err("mapping is retiring"));}
        spec.validate(pool.bytes()).map_err(error)?;
        let address=unsafe {pool.address()}.map_err(error)?;
        prepare_tensor_for_device(&spec,address,pool.bytes(),pool.device_target(),self.state.clone())
        })?;
        tensor.into_capsule(py)
    }
    pub(crate) fn close(&self,py:Python<'_>)->PyResult<()> {
        py.without_gil(||omni_native_runtime::task::block_on(self.close_owned(false)))
    }
    pub(crate) fn close_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        self.submit_close(py,event_loop,port,false)
    }
    /// Retirement accepts aliases that are still alive. Their final native
    /// view release keeps this owner through the actual device fence and ACK.
    pub(crate) fn retire(&self,py:Python<'_>)->PyResult<()> {
        py.without_gil(||omni_native_runtime::task::block_on(self.close_owned(true)))
    }
    pub(crate) fn retire_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        self.submit_close(py,event_loop,port,true)
    }
}
impl MappedPool {
    async fn close_owned(&self,retire:bool)->PyResult<()> {self.close_native(retire).await.map_err(error)}
    pub(crate) async fn close_native(&self,retire:bool)->omni_flow_data_flow_v2::types::Result<()> {
        self.state._client.owner()?;
        let pool=self.state.pool.lock_async().await;
        if retire {self.state.retiring.store(true,Ordering::Release);}
        if self.state.views.load(Ordering::Acquire)!=0 {
            if retire {return Ok(());}
            return Err(omni_flow_data_flow_v2::DataFlowError::Busy("mapped tensor views are still alive".into()));
        }
        self.state.retiring.store(true,Ordering::Release);
        drop(pool);
        self.state.close_and_join().await
    }
    fn submit_close(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,retire:bool)->PyResult<Py<PyAny>> {
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.close_owned(retire).await},|(),py|Ok(py.None()),|error|error,||Ok(()))
    }

}
/// Caller holds its state lock, has validated a live native grant/mapping,
/// and disallows close/record while the exported view count is nonzero.
pub(crate) fn prepare_tensor(spec:&TensorSpec,address:u64,bytes:usize,device:Option<u32>,owner:Arc<dyn TensorOwner>)->PyResult<PreparedTensor> {
    let target = device.map(|ordinal| omni_flow_data_flow_v2::memory::DeviceTarget {
        kind: omni_flow_data_flow_v2::memory::DeviceKind::Cuda,
        ordinal,
    });
    prepare_tensor_for_device(spec, address, bytes, target, owner)
}
pub(crate) fn prepare_tensor_for_device(
    spec: &TensorSpec,
    address: u64,
    bytes: usize,
    device: Option<omni_flow_data_flow_v2::memory::DeviceTarget>,
    owner: Arc<dyn TensorOwner>,
) -> PyResult<PreparedTensor> {
    let TensorLayout {address,device,dtype,shape,strides}=prepare_layout_for_device_owned(spec,address,bytes,device)
        .map_err(LayoutError::into_python)?;
    // Retain while the caller still holds its grant/mapping lock. The safe
    // descriptor can cross a GIL handoff; close/record must now reject it.
    owner.retain_view();
    Ok(PreparedTensor {address,device,dtype,shape,strides,owner:ViewLease(owner)})
}
struct TensorLayout {address:u64,device:Device,dtype:DType,shape:Vec<i64>,strides:Vec<i64>}
enum LayoutError {Native(omni_flow_data_flow_v2::DataFlowError),Invalid(&'static str)}
impl LayoutError {
    fn into_python(self)->PyErr {match self {Self::Native(value)=>error(value),Self::Invalid(message)=>PyValueError::new_err(message)}}
    fn into_native(self)->omni_flow_data_flow_v2::DataFlowError {match self {Self::Native(value)=>value,Self::Invalid(message)=>omni_flow_data_flow_v2::DataFlowError::Invalid(message.into())}}
}
fn prepare_layout_for_device_owned(
    spec: &TensorSpec,
    address: u64,
    bytes: usize,
    device: Option<omni_flow_data_flow_v2::memory::DeviceTarget>,
) -> Result<TensorLayout, LayoutError> {
    spec.validate(bytes).map_err(LayoutError::Native)?;let dtype=dl_dtype_owned(spec.dtype)?;
    // The actual export and pure preflight share these exact original checks.
    let address=address.checked_add(spec.offset as u64).ok_or(LayoutError::Invalid("DLPack address overflow"))?;
    let device=match device {
        Some(target)=>{
            let dl_kind=target.kind.dlpack_device_type()
                .ok_or(LayoutError::Invalid("NPU DLPack tensor export requires the reserved Ascend/torch_npu adapter"))?;
            Device {kind:dl_kind,id:i32::try_from(target.ordinal).map_err(|_|LayoutError::Invalid("DLPack device ordinal"))?}
        }
        None=>Device {kind:1,id:0},
    };
    let shape=spec.shape.iter().map(|d|i64::try_from(*d).map_err(|_|LayoutError::Invalid("DLPack shape overflow"))).collect::<Result<Vec<_>,_>>()?;
    let strides=spec.strides().map_err(LayoutError::Native)?.into_iter().map(|s|i64::try_from(s).map_err(|_|LayoutError::Invalid("DLPack stride overflow"))).collect::<Result<Vec<_>,_>>()?;
    Ok(TensorLayout {address,device,dtype,shape,strides})
}
pub(crate) fn validate_tensor_layout_owned(spec:&TensorSpec,address:u64,bytes:usize,device:Option<u32>)->omni_flow_data_flow_v2::types::Result<()> {
    let target = device.map(|ordinal| omni_flow_data_flow_v2::memory::DeviceTarget {
        kind: omni_flow_data_flow_v2::memory::DeviceKind::Cuda,
        ordinal,
    });
    validate_tensor_layout_for_device_owned(spec, address, bytes, target)
}
pub(crate) fn validate_tensor_layout_for_device_owned(
    spec: &TensorSpec,
    address: u64,
    bytes: usize,
    target: Option<omni_flow_data_flow_v2::memory::DeviceTarget>,
) -> omni_flow_data_flow_v2::types::Result<()> {
    prepare_layout_for_device_owned(spec,address,bytes,target).map(drop).map_err(LayoutError::into_native)
}

struct ViewLease(Arc<dyn TensorOwner>);
impl Drop for ViewLease {fn drop(&mut self) {self.0.clone().release_view();}}
// No raw pointers or Python objects cross the GIL handoff. A failed capsule
// allocation drops this exact retained reference, just like normal deletion.
pub(crate) struct PreparedTensor {address:u64,device:Device,dtype:DType,shape:Vec<i64>,strides:Vec<i64>,owner:ViewLease}
impl PreparedTensor {
    pub(crate) fn into_capsule(self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let Self {address,device,dtype,shape,strides,owner}=self;
        let mut holder=Box::new(Export {
            managed:Managed {tensor:Tensor {data:if shape.contains(&0){std::ptr::null_mut()}else{address as *mut c_void},device,ndim:shape.len() as i32,
                dtype,shape:std::ptr::null(),strides:std::ptr::null(),offset:0},context:std::ptr::null_mut(),deleter:Some(delete)},
            shape,strides,_owner:owner,
        });
        holder.managed.tensor.shape=holder.shape.as_ptr();holder.managed.tensor.strides=holder.strides.as_ptr();
        let raw=Box::into_raw(holder);
        let capsule=unsafe {ffi::PyCapsule_New(raw.cast(),c"dltensor".as_ptr(),Some(capsule_delete))};
        if capsule.is_null() {unsafe {drop(Box::from_raw(raw));}return Err(PyErr::fetch(py));}
        Ok(unsafe {Bound::from_owned_ptr(py,capsule)}.unbind())
    }
}

#[repr(C)] struct Device {kind:i32,id:i32}
#[repr(C)] struct DType {code:u8,bits:u8,lanes:u16}
#[repr(C)] struct Tensor {data:*mut c_void,device:Device,ndim:i32,dtype:DType,shape:*const i64,strides:*const i64,offset:u64}
#[repr(C)] struct Managed {tensor:Tensor,context:*mut c_void,deleter:Option<unsafe extern "C" fn(*mut Managed)>}
// Managed is first; the legacy DLPack capsule points exactly at this prefix.
#[repr(C)] struct Export {managed:Managed,shape:Vec<i64>,strides:Vec<i64>,_owner:ViewLease}
unsafe extern "C" fn delete(value:*mut Managed) {if !value.is_null(){drop(Box::from_raw(value.cast::<Export>()));}}
unsafe extern "C" fn capsule_delete(value:*mut ffi::PyObject) {
    // torch renames a consumed capsule to used_dltensor and owns its deleter.
    if ffi::PyCapsule_IsValid(value,c"dltensor".as_ptr())==1 {
        let pointer=ffi::PyCapsule_GetPointer(value,c"dltensor".as_ptr());if !pointer.is_null(){delete(pointer.cast());}
    }
}
fn dl_dtype_owned(value:Dtype)->Result<DType,LayoutError> {
    let (code,bits)=match value {
        Dtype::Bool=>(6,8),Dtype::U8=>(1,8),Dtype::U16=>(1,16),Dtype::U32=>(1,32),Dtype::U64=>(1,64),
        Dtype::I8=>(0,8),Dtype::I16=>(0,16),Dtype::I32=>(0,32),Dtype::I64=>(0,64),
        Dtype::F16=>(2,16),Dtype::Bf16=>(4,16),Dtype::F32=>(2,32),Dtype::F64=>(2,64),
        // Legacy DLPack has no unambiguous float8 subtype. Export as uint8
        // and let the framework perform an explicit zero-copy dtype view.
        Dtype::Float8E4m3fn|Dtype::Float8E5m2=>return Err(LayoutError::Invalid("export float8 storage as u8 then apply an explicit dtype view")),
    };Ok(DType {code,bits,lanes:1})
}

#[cfg(test)]
mod layout_tests {
    use super::*;
    #[test]
    fn preflight_and_export_share_strided_span_offset_and_address_checks() {
        let spec=TensorSpec{dtype:Dtype::F32,shape:vec![2,2],strides:vec![4,2],offset:4};
        assert!(validate_tensor_layout_owned(&spec,128,32,None).is_ok());
        assert!(validate_tensor_layout_owned(&spec,128,31,None).is_err());
        let layout=prepare_layout_for_device_owned(&spec,128,32,None).unwrap_or_else(|_|panic!("valid layout"));
        assert_eq!(layout.address,132);assert_eq!(layout.strides,[4,2]);
        assert!(validate_tensor_layout_owned(&spec,u64::MAX,32,None).is_err());
        assert!(validate_tensor_layout_owned(&spec,128,32,Some(u32::MAX)).is_err());
        let mut unaligned=spec.clone();unaligned.offset=1;
        assert!(validate_tensor_layout_owned(&unaligned,128,64,None).is_err());
        let mut overflow=spec;overflow.shape=vec![usize::MAX,2];
        assert!(validate_tensor_layout_owned(&overflow,128,usize::MAX,None).is_err());
    }
    #[test]
    fn raw_float8_export_remains_rejected_but_checked_byte_carrier_is_supported() {
        let mut spec=TensorSpec::contiguous(Dtype::Float8E4m3fn,vec![8]);
        assert!(validate_tensor_layout_owned(&spec,128,8,None).is_err());
        spec.dtype=Dtype::U8;
        assert!(validate_tensor_layout_owned(&spec,128,8,None).is_ok());
    }
}
