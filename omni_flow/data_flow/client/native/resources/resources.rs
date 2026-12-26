//! Framework resource workflow. Rust owns IDs, load locks, native grants and
//! polling; Python only creates tensors and supplies the actual CUDA stream.
#[path="workspace.rs"]
pub(crate) mod workspace;
#[path="../../../../compute_flow/llm/backends/sglang/native/forward_workspace.rs"]
pub(crate) mod forward_workspace;
#[path="prepared_output.rs"]
pub(crate) mod prepared_output;
#[path="graph_inputs.rs"]
pub(crate) mod graph_inputs;
#[path="manager_close.rs"]
pub(crate) mod manager_close;
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::{client::{Client,error},tensor::{TensorOwner,prepare_tensor_for_device}};
use omni_flow_data_flow_v2::{sdk::{RpcClient,pool_owner::{NativePoolOwner as Mapping,NativePoolRegistry},host::{self,HostGrant}},
    service::{producer,reader,protocol::{HostAttach,ProducerAttach}},
    global_param::request_refs::RankComponent,memory::{ImportedDeviceRead,ImportedDeviceWrite,RetainedDeviceMappings},
    tmp_param::TensorSpec,types::{DataFlowError,Result}};
use parking_lot::Mutex;
use omni_native_runtime::io::StateMutex;
use pyo3::{prelude::*,exceptions::{PyValueError,PyRuntimeError}};
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
use std::{collections::HashMap,sync::{Arc,atomic::{AtomicUsize,AtomicBool,Ordering}},time::{Duration,Instant},task::Poll,ffi::c_void};
#[path="weight_async.rs"] mod weight_async;
#[path="serving.rs"]
mod serving;
#[path="input_views.rs"] mod input_views;
#[path="input_projection.rs"]
mod input_projection;
#[path="input_cleanup.rs"] pub(crate) mod input_cleanup;

#[derive(Clone,Deserialize)]
#[serde(deny_unknown_fields)]
struct Pools {weight:String,#[serde(default)] tmp:String}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {model:String,revision:String,devices:HashMap<String,Pools>,
    #[serde(default)] inline_e4m3fn_overflow:omni_flow_data_flow_v2::sdk::input::E4m3fnOverflow}
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExternalOutputs {owner:omni_flow_data_flow_v2::lifecycle::OwnerToken,request:u64,operation:u64,
    names:Vec<String>,logical_names:Vec<String>,specs:Vec<TensorSpec>,device:String,capability:Value,
    #[serde(default)] read_only:bool}
struct RequestAttempt {client:Arc<RpcClient>,request:u64,armed:bool}
struct WeightAttempt {client:Arc<RpcClient>,key:Value,pool:String,ticket:Value,armed:bool}
impl Drop for WeightAttempt {
    fn drop(&mut self) {if self.armed {let _=self.client.call(json!({"method":"cpu_weight","request":{
        "operation":"abort_tensor","key":self.key,"pool":self.pool,"ticket":self.ticket}}));}}
}
impl RequestAttempt {
    fn new(client:&Arc<RpcClient>)->Result<Self> {
        let request=client.next_request_id()?;let result=Self {client:client.clone(),request,armed:true};
        client.call(json!({"method":"transfer","request":{"operation":"begin_request","owner":client.owner()?,"request":request}}))?;Ok(result)
    }
    fn retain(&mut self) {self.armed=false;}
}
impl Drop for RequestAttempt {
    fn drop(&mut self) {if self.armed {if let Ok(owner)=self.client.owner() {
        let _=self.client.call(json!({"method":"transfer","request":{"operation":"cancel_request","owner":owner,"request":self.request}}));
        let _=self.client.call(json!({"method":"transfer","request":{"operation":"release_request","owner":owner,"request":self.request}}));
    }}}
}
enum Backend {Host(HostGrant),Read(ImportedDeviceRead),Write(ImportedDeviceWrite)}
impl Backend {
    fn device_target(&self, ordinal: Option<u32>) -> Option<omni_flow_data_flow_v2::memory::DeviceTarget> {
        let ordinal = ordinal?;
        let kind = match self {
            Backend::Host(_) => return None,
            Backend::Read(grant) => grant.device_kind(),
            Backend::Write(grant) => grant.device_kind(),
        };
        Some(omni_flow_data_flow_v2::memory::DeviceTarget { kind, ordinal })
    }
}
struct Access {backend:Backend,recorded:bool,finished:bool,lengths:Vec<usize>}
impl Access {
    fn attach(client:&RpcClient,request:u64,operation:u64,device:Option<u32>,read_only:bool)->Result<Self> {
        omni_native_runtime::task::block_on(Self::attach_async(client,request,operation,device,read_only))
    }
    async fn attach_async(client:&RpcClient,request:u64,operation:u64,device:Option<u32>,read_only:bool)->Result<Self> {
        let owner=client.owner()?;let participant=RankComponent {rank:0,component:0};
        let backend=unsafe {match device {
            None=>host::attach_with_registry_async(client.socket(),&HostAttach {owner,request,operation,participant,host:true},Duration::from_secs(30),client.pool_registry()).await.map(Backend::Host),
            Some(ordinal)=> {let attach=ProducerAttach {owner,request,operation,participant};
                if read_only {reader::attach_async(client.socket(),&attach,ordinal,Duration::from_secs(30)).await.map(Backend::Read)}
                else {producer::attach_async(client.socket(),&attach,ordinal,Duration::from_secs(30)).await.map(Backend::Write)}
            }
        }}?;
        let mut result=Self {backend,recorded:false,finished:false,lengths:vec![]};
        // Borrowing the native views establishes the actual access grant even
        // though framework tensors use the separately retained pool mapping.
        result.lengths=unsafe {match &mut result.backend {
            Backend::Host(g)=>g.views()?.iter().map(|v|v.bytes).collect(),Backend::Read(g)=>g.views()?.iter().map(|v|v.bytes).collect(),Backend::Write(g)=>g.views()?.iter().map(|v|v.bytes).collect(),
        }};
        Ok(result)
    }
    async fn checkpoint_async(&mut self,stream:Option<u64>)->Result<()> {
        if self.finished || self.recorded {return Err(invalid("completed range requires a live producer grant"));}
        match &mut self.backend {
            Backend::Host(_)=>Ok(()), // caller's explicit synchronous CPU join contract
            Backend::Read(_)=>Err(invalid("completed range requires a writable grant")),
            Backend::Write(grant)=> {
                grant.prepare_checkpoints()?;
                unsafe {grant.record_checkpoint(stream.ok_or_else(||invalid("completed CUDA range requires its actual producer stream"))? as usize as *mut c_void)}?;
                loop {match grant.poll_checkpoint() {
                    Poll::Ready(result)=>return result,
                    Poll::Pending=>omni_native_runtime::io::sleep(Duration::from_micros(100)).await?,
                }}
            },
        }
    }
    fn finish(&mut self,stream:Option<u64>)->Result<()> {
        omni_native_runtime::task::block_on(self.finish_async(stream))
    }
    async fn finish_async(&mut self,stream:Option<u64>)->Result<()> {
        if self.finished {return Ok(());}
        if !self.recorded {unsafe {match &mut self.backend {
            Backend::Host(grant)=>{grant.close_async().await?;self.finished=true;return Ok(());},
            Backend::Read(grant)=>grant.record_completion(stream.ok_or_else(||invalid("CUDA completion stream required"))? as usize as *mut c_void)?,
            Backend::Write(grant)=>grant.record_completion(stream.ok_or_else(||invalid("CUDA completion stream required"))? as usize as *mut c_void)?,
        }}self.recorded=true;}
        loop {let result=match &mut self.backend {Backend::Read(g)=>g.poll(),Backend::Write(g)=>g.poll(),Backend::Host(_)=>unreachable!()};
            match result {
                Poll::Ready(result)=>{result?;self.finished=true;return Ok(())},
                // CUDA event query has no socket readiness contract. Keep the
                // actual event owner and suspend, without occupying a worker.
                Poll::Pending=>omni_native_runtime::io::sleep(Duration::from_micros(100)).await?,
            }
        }
    }
}
struct ResourceView {allocation_index:usize,mapping:Option<Arc<Mapping>>,_retained:Option<RetainedDeviceMappings>,address:u64,spec:TensorSpec,offset:usize,bytes:usize,device:Option<u32>,
    allocation:Value,
    views:AtomicUsize,pid:u32,access:Arc<StateMutex<Option<Access>>>,
    // Only completed read descriptors carry a binding. Keep it with the grant,
    // never in a name-only cache that could outlive release/reallocation.
    read_layout:Mutex<Option<Value>>,
    published_views:Mutex<Vec<(TensorSpec,Value)>>,
    cache_key:Mutex<Option<String>>}
impl TensorOwner for ResourceView {
    fn retain_view(&self) {self.views.fetch_add(1,Ordering::AcqRel);}
    fn release_view(self:Arc<Self>) {self.views.fetch_sub(1,Ordering::AcqRel);}
}
impl Drop for ResourceView {
    fn drop(&mut self) {if self.pid!=std::process::id() {std::mem::forget(self.access.clone());std::mem::forget(self.mapping.clone());if let Some(retained)=self._retained.take() {std::mem::forget(retained);}}}
}
#[pyclass(name="ResourceTensor")]
pub struct ResourceTensor {view:Arc<ResourceView>,output_name:Option<String>,peer_capabilities:Vec<Value>,allocation_index:usize}
#[pymethods]
impl ResourceTensor {
    #[getter] fn peer_capabilities(&self)->String {serde_json::to_string(&self.peer_capabilities).unwrap()}
    #[getter] fn allocation_index(&self)->usize {self.allocation_index}
    // Allocation identity travels with the returned handle; logical aliases
    // may be rebound by another activation before Python exports this tensor.
    #[getter] fn output_name(&self)->Option<String> {self.output_name.clone()}
    #[getter] fn spec_json(&self)->String {serde_json::to_string(&self.view.spec).unwrap()}
    #[getter] fn live_views(&self)->usize {self.view.views.load(Ordering::Acquire)}
    #[pyo3(signature=(spec_json=None))]
    fn dlpack(&self,py:Python<'_>,spec_json:Option<&str>)->PyResult<Py<PyAny>> {
        if self.view.pid!=std::process::id() {return Err(PyRuntimeError::new_err("resource tensor inherited across fork"));}
        let tensor=py.without_gil(|| {
        let access=self.view.access.lock();
        let Some(access_ref)=access.as_ref() else {return Err(PyRuntimeError::new_err("resource tensor access is closed"));};
        let (address, device_target)=if let Some(mapping)=&self.view.mapping {
            let mut pool=mapping.pool.lock();
            let addr=unsafe {pool.address()}.map_err(error)?.checked_add(self.view.offset as u64)
                .ok_or_else(||PyValueError::new_err("resource offset overflow"))?;
            (addr, pool.device_target())
        } else {(self.view.address, access_ref.backend.device_target(self.view.device))};
        let mut spec=match spec_json {Some(json)=>serde_json::from_str::<TensorSpec>(json).map_err(|e|PyValueError::new_err(e.to_string()))?,None=>self.view.spec.clone()};
        if spec.offset<self.view.spec.offset || spec.span_end().map_err(error)?>self.view.spec.span_end().map_err(error)? {return Err(PyValueError::new_err("resource subview escapes original tensor"));}
        if matches!(spec.dtype,omni_flow_data_flow_v2::weight_share::Dtype::Float8E4m3fn|omni_flow_data_flow_v2::weight_share::Dtype::Float8E5m2) {spec.dtype=omni_flow_data_flow_v2::weight_share::Dtype::U8;}
        prepare_tensor_for_device(&spec,address,self.view.bytes,device_target,self.view.clone())
        })?;
        tensor.into_capsule(py)
    }
}
struct PreparedInputView {view:Arc<ResourceView>,name:Option<String>,address:u64,spec:TensorSpec}
fn capture_prepared_inputs(py:Python<'_>,inputs:Vec<(Py<ResourceTensor>,u64,String)>)->PyResult<Vec<PreparedInputView>> {
    inputs.into_iter().map(|(tensor,address,spec)| {
        let tensor=tensor.borrow(py);
        Ok(PreparedInputView {view:tensor.view.clone(),name:tensor.output_name.clone(),address,
            spec:serde_json::from_str(&spec).map_err(|e|PyValueError::new_err(e.to_string()))?})
    }).collect()
}
#[derive(Clone,Copy,PartialEq,Eq)]
enum EntryAccess {Writing,Reading,Retired}
impl EntryAccess {fn is_reading(self)->bool {self==Self::Reading}}
struct Entry {view:Arc<ResourceView>,request:u64,operation:u64,access_state:EntryAccess,key:Value,pool:String}
// Discovery borrows an immutable weak hint, never the mutation gate of an
// unrelated producer. The entry and its real grant remain the authority.
struct ResourceEntryCell {entry:StateMutex<Option<Entry>>,published:std::sync::OnceLock<(u64,std::sync::Weak<ResourceView>)>,workspace:Mutex<Option<Arc<workspace::Workspace>>>}
impl ResourceEntryCell {
    fn new()->Self {Self {entry:StateMutex::new(None),published:std::sync::OnceLock::new(),workspace:Mutex::new(None)}}
    fn publish(&self,operation:u64,view:&Arc<ResourceView>) {
        // Each Tmp name contains its operation ID and is installed once.
        let _=self.published.set((operation,Arc::downgrade(view)));
    }
}
impl std::ops::Deref for ResourceEntryCell {type Target=StateMutex<Option<Entry>>;fn deref(&self)->&Self::Target {&self.entry}}
type EntryCell=Arc<ResourceEntryCell>;
type LockCell=Arc<StateMutex<Option<(u64,String,Value)>>>;
struct State {workspace_preparations:std::collections::BTreeMap<u64,usize>,serving_requests:std::collections::BTreeMap<u64,bool>,weights:HashMap<(String,String),EntryCell>,
    tmp:HashMap<(u64,String),EntryCell>,aliases:HashMap<(u64,String),String>}
#[pyclass(name="NativeResources")]
#[derive(Clone)]
pub struct NativeResources {inner:Arc<Resources>}
pub struct Resources {retained_forwards:Arc<crate::retained_forward::Registry>,pool_mappings:Arc<NativePoolRegistry>,inline_e4m3fn_overflow:omni_flow_data_flow_v2::sdk::input::E4m3fnOverflow,client:Arc<RpcClient>,completions:Arc<crate::completion::Worker>,pools:HashMap<String,Pools>,model:String,revision:String,endpoint:String,remote_address:Option<String>,load_scope:u64,load_locks:Arc<Mutex<HashMap<String,LockCell>>>,state:Mutex<State>,retirement_started:AtomicBool,closed:AtomicBool,close_gate:StateMutex<()>,manager_close:StateMutex<manager_close::ManagerClose>}
impl std::ops::Deref for NativeResources {type Target=Resources;fn deref(&self)->&Resources {&self.inner}}
fn invalid(message:&str)->DataFlowError {DataFlowError::Invalid(message.into())}
fn parse_resource_device(value:&str)->Result<Option<omni_flow_data_flow_v2::memory::DeviceTarget>> {
    if value=="cpu" {
        Ok(None)
    } else {
        omni_flow_data_flow_v2::memory::DeviceTarget::parse_spec(value)
            .map(Some)
            .ok_or_else(||invalid("resource device must be cpu, cuda:N, or npu:N"))
    }
}
fn device(value:&str)->Result<Option<u32>> {
    parse_resource_device(value).map(|target|target.map(|item|item.ordinal))
}
pub(crate) fn resources(client:&Client,pools:&str)->PyResult<NativeResources> {
    client.inner.owner().map_err(error)?;
    let config:Config=serde_json::from_str(pools).map_err(|e|PyValueError::new_err(e.to_string()))?;
    if config.model.is_empty() || config.revision.is_empty() {return Err(PyValueError::new_err("resource model/revision identity required"));}
    for (d,p) in &config.devices {device(d).map_err(error)?;if p.weight.is_empty() || (d=="cpu" && p.tmp.is_empty()){return Err(PyValueError::new_err("resource pool names are required"));}}
    let health=client.inner.call(json!({"method":"health"})).map_err(error)?;
    let endpoint=health["endpoint"].as_str().ok_or_else(||PyRuntimeError::new_err("MM endpoint unavailable"))?.to_string();
    let remote_address=health["remote_address"].as_str().map(str::to_string);
    Ok(NativeResources {inner:Arc::new(Resources {retained_forwards:client.retained_forwards.clone(),pool_mappings:NativePoolRegistry::new(client.inner.clone()),inline_e4m3fn_overflow:config.inline_e4m3fn_overflow,client:client.inner.clone(),completions:client.completions.clone(),pools:config.devices,model:config.model,revision:config.revision,endpoint,remote_address,load_scope:client.inner.next_request_id().map_err(error)?,load_locks:Arc::default(),
        state:Mutex::new(State {workspace_preparations:std::collections::BTreeMap::new(),serving_requests:std::collections::BTreeMap::new(),weights:HashMap::new(),tmp:HashMap::new(),aliases:HashMap::new()}),retirement_started:AtomicBool::new(false),closed:AtomicBool::new(false),close_gate:StateMutex::new(()),manager_close:StateMutex::new(manager_close::ManagerClose::default())})})
}
impl NativeResources {
    pub(crate) fn same_owner(&self,other:&Self)->bool {Arc::ptr_eq(&self.inner,&other.inner)}
    pub(crate) fn ensure_retained_drained(&self)->Result<()> {self.retained_forwards.ensure_drained_for_shutdown()}
    pub(crate) fn native_client(&self)->Arc<RpcClient> {self.client.clone()}
    pub(crate) fn native_pool_owner(&self)->Arc<NativePoolRegistry> {self.pool_mappings.clone()}
    fn serving_borrow(&self,request:Option<u64>,epoch:Option<u64>)->PyResult<Option<omni_flow_data_flow_v2::global_param::transfers::ServingBorrow>> {
        match (request,epoch) {
            (None,None)=>Ok(None),
            (Some(serving_request),Some(epoch))=>Ok(Some(omni_flow_data_flow_v2::global_param::transfers::ServingBorrow {
                serving_owner:self.client.owner().map_err(error)?,serving_request,epoch})),
            _=>Err(PyValueError::new_err("serving request and epoch must be supplied together")),
        }
    }
    async fn rollback_serving_external(&self,bundle:ExternalOutputs,borrow:omni_flow_data_flow_v2::global_param::transfers::ServingBorrow)->Result<()> {
        match self.client.abort_unsubmitted_serving_operation_async(bundle.request,bundle.operation,borrow.serving_request,borrow.epoch).await {
            Ok(_)=>Ok(()),
            Err(DataFlowError::Busy(_))=>self.release_external_outputs_owned(bundle).await,
            Err(error)=>Err(error),
        }
    }
    async fn acquire_weight_load_lock_owned(&self,device_name:&str,owner_id:&str,timeout:f64)->Result<()> {
        if owner_id.is_empty() || !timeout.is_finite() || timeout<0.0 {return Err(invalid("load lock owner/timeout"));}
        let pool=self.pool_name(device_name,true)?;
        let deadline=Instant::now()+Duration::from_secs_f64(timeout);
        let cell=self.load_lock(&pool);
        loop {
            self.check()?;
            let mut held=cell.lock_async().await;
            self.check()?;
            if let Some((scope,current,_))=held.as_ref() {
                if *scope==self.load_scope && current==owner_id {return Ok(());}
            } else {
                match self.rpc_async("cpu_weight",json!({"operation":"acquire_tensor_load_lock","owner":self.client.owner()?,"pool":pool})).await {
                    Ok(response)=>{*held=Some((self.load_scope,owner_id.into(),response["token"].clone()));return Ok(())},
                    Err(DataFlowError::Busy(_))=>{},
                    Err(error)=>return Err(error),
                }
            }
            drop(held);
            if Instant::now()>=deadline {return Err(DataFlowError::Busy("device load lock deadline".into()));}
            omni_native_runtime::io::sleep(Duration::from_millis(5)).await?;
        }
    }
    async fn release_weight_load_lock_owned(&self,device_name:&str,owner_id:&str)->Result<()> {
        let pool=self.pool_name(device_name,true)?;
        self.check()?;
        let cell=self.load_lock(&pool);let mut held=cell.lock_async().await;
        let (scope,current,token)=held.as_ref().ok_or_else(||invalid("device load lock is not held"))?;
        if *scope!=self.load_scope || current!=owner_id {return Err(invalid("device load lock owner mismatch"));}
        self.rpc_async("cpu_weight",json!({"operation":"release_tensor_load_lock","token":token,"pool":pool})).await?;
        held.take();Ok(())
    }
    async fn close_owned(&self,streams:HashMap<u32,u64>)->Result<()> {
            self.client.owner()?;
            let _closing=self.close_gate.lock_async().await;
            {
                let state=self.state.lock();
                self.retirement_started.store(true,Ordering::Release);
                if !state.workspace_preparations.is_empty() {return Err(DataFlowError::Busy("workspace preparation is still accepted by the original resource owner".into()));}
            }
            if self.closed.swap(true,Ordering::AcqRel) {return Ok(());}
            let result=async {
            self.close_serving_requests_owned().await?;
            // Every multi-Tmp caller locks by (request,name); weights use a
            // single (pool,name) gate. Preserve those orders during shutdown.
            let entries={let state=self.state.lock();
                let mut weights=state.weights.iter().collect::<Vec<_>>();weights.sort_by(|a,b|a.0.cmp(b.0));
                let mut tmp=state.tmp.iter().collect::<Vec<_>>();tmp.sort_by(|a,b|a.0.cmp(b.0));
                weights.into_iter().map(|(_,cell)|cell.clone())
                    .chain(tmp.into_iter().map(|(_,cell)|cell.clone())).collect::<Vec<_>>()};
            self.retire_workspace_anchors_owned(&entries,&streams).await?;
            let mut cached=Vec::with_capacity(entries.len());
            for cell in &entries {cached.push(cell.lock_async().await);}
            // An Access is the physical fence for a whole batch, potentially
            // shared by several independent named views. Lock every original
            // grant before checking all views; never close one entry early.
            let mut accesses=cached.iter().filter_map(|entry|entry.as_ref())
                .map(|entry|(entry.view.access.clone(),entry.view.device)).collect::<Vec<_>>();
            accesses.sort_by_key(|(access,_)|Arc::as_ptr(access) as usize);
            accesses.dedup_by(|a,b|Arc::ptr_eq(&a.0,&b.0));
            let mut grants=Vec::with_capacity(accesses.len());
            for (access,device) in &accesses {grants.push((access.lock_async().await,*device));}
            for entry in cached.iter().filter_map(|entry|entry.as_ref()) {
                let live_views=entry.view.views.load(Ordering::Acquire);
                if live_views!=0 {return Err(DataFlowError::Busy(format!("resource tensors still have live views: key={} pool={} views={live_views}",entry.key,entry.pool)));}
            }
            let mut operations=std::collections::HashSet::new();
            for entry in cached.iter().filter_map(|entry|entry.as_ref()) {
                if entry.access_state==EntryAccess::Writing {self.rpc_async("transfer",json!({"operation":"cancel_request","owner":self.client.owner()?,"request":entry.request})).await?;}
                if entry.access_state!=EntryAccess::Retired {operations.insert((entry.request,entry.operation));}
            }
            for (access,device) in &mut grants {
                if let Some(access)=access.as_mut() {access.finish_async(device.and_then(|d|streams.get(&d).copied())).await?;}
                access.take();
            }
            drop(grants);
            for (request,operation) in &operations {self.wait_terminal_async(*request,*operation,true).await?;}
            // Retired producers no longer have an operation to observe, but
            // their request still owns published snapshot names until release.
            let requests=cached.iter().filter_map(|entry|entry.as_ref()).map(|entry|entry.request)
                .collect::<std::collections::HashSet<_>>();
            for request in requests {self.client.release_request_and_wait_async(request).await?;}
            for entry in &mut cached {entry.take();}
            drop(cached);
            self.pool_mappings.close().await?;
            // Release the load lock only after admitted writers physically drain.
            let locks={self.load_locks.lock().iter().map(|(pool,cell)|(pool.clone(),cell.clone())).collect::<Vec<_>>()};
            for (pool,cell) in locks {
                let mut held=cell.lock_async().await;
                if let Some((scope,_,token))=held.as_ref() {
                    if *scope!=self.load_scope {continue;}
                    self.rpc_async("cpu_weight",json!({"operation":"release_tensor_load_lock","token":token,"pool":pool})).await?;
                    held.take();
                }
            }
            Ok(())}.await;if result.is_err() {self.closed.store(false,Ordering::Release);}result
    }
    async fn create_output_batch_owned(&self,outputs:Vec<omni_flow_data_flow_v2::sdk::output_batch::Output>)->Result<Vec<ResourceTensor>> {
        let count=outputs.len();
        let groups=omni_flow_data_flow_v2::sdk::output_batch::plan(outputs)?;
        for group in &groups {self.pool_name(&group.device,false)?;device(&group.device)?;}
        let mut result=(0..count).map(|_|None).collect::<Vec<_>>();
        for group in groups {
            let values=self.create_outputs_owned(group.request,group.names,group.specs,&group.device,group.participants).await?;
            if values.len()!=group.indices.len() {return Err(invalid("native output batch coverage"));}
            for (index,value) in group.indices.into_iter().zip(values) {result[index]=Some(value);}
        }
        result.into_iter().map(|value|value.ok_or_else(||invalid("native output batch coverage"))).collect()
    }
    async fn create_outputs_owned(&self,request:u64,names:Vec<String>,specs:Vec<TensorSpec>,device_name:&str,participants:usize)->Result<Vec<ResourceTensor>> {
        if participants==0 || participants>256 {return Err(invalid("output participant count must be 1..256"));}
        if names.len()!=specs.len() {return Err(invalid("temporary name/spec count"));}
            let pool=self.pool_name(device_name,false)?;let d=device(device_name)?;
            let logical_names=names;let operation=self.client.next_operation_id(request)?;
            let names=logical_names.iter().map(|name|format!("{name}#{operation}")).collect::<Vec<_>>();
            // Stable lock order prevents overlapping batches from deadlocking.
            let mut order=(0..names.len()).collect::<Vec<_>>();order.sort_by_key(|i|&names[*i]);
            let ordered=order.iter().map(|i|names[*i].clone()).collect::<Vec<_>>();let cells=self.tmp_entries(request,&ordered)?;
            let mut entries=Vec::with_capacity(cells.len());for cell in &cells {entries.push(cell.lock_async().await);}self.check()?;
            if entries.iter().any(|e|e.is_some()) {return Err(DataFlowError::Busy("temporary output already exists in request".into()));}
            let diagnostic=omni_flow_data_flow_v2::sdk::history_diagnostics::Timer::wall(request,operation,"output.tmp.submit");
            let submitted=self.rpc_async("tmp",json!({"operation":"submit_tensor","owner":self.client.owner()?,"request":request,"operation_id":operation,"pool":pool,"names":names,"specs":specs,"participants":participants,"return_layout":true})).await;
            diagnostic.finish(submitted.is_ok());let submitted=submitted?;
            let layouts=if submitted["views"].is_array() {submitted} else {
                let diagnostic=omni_flow_data_flow_v2::sdk::history_diagnostics::Timer::wall(request,operation,"output.tmp.layout_wait");
                let result=self.client.tensor_producer_layout_async(self.client.owner()?,request,operation).await;
                diagnostic.finish(result.is_ok());result?
            };
            let layouts=layouts["views"].as_array().filter(|v|v.len()==names.len()).ok_or_else(||invalid("temporary producer layout count"))?;
            let diagnostic=omni_flow_data_flow_v2::sdk::history_diagnostics::Timer::wall(request,operation,"output.tmp.attach");
            let access=Access::attach_async(&self.client,request,operation,d,false).await;
            diagnostic.finish(access.is_ok());let access=Arc::new(StateMutex::new(Some(access?)));
            let diagnostic=omni_flow_data_flow_v2::sdk::history_diagnostics::Timer::wall(request,operation,"output.tmp.map");
            let mut views=Vec::with_capacity(layouts.len());for (i,layout) in layouts.iter().enumerate() {views.push(self.view_async(&pool,d,layout,access.clone(),i).await?);}
            diagnostic.finish(true);
            for ((entry,cell),i) in entries.iter_mut().zip(&cells).zip(order) {cell.publish(operation,&views[i]);**entry=Some(Entry {view:views[i].clone(),request,operation,access_state:EntryAccess::Writing,key:Value::Null,pool:pool.clone()});}
            {let mut state=self.state.lock();for (logical,physical) in logical_names.into_iter().zip(&names) {state.aliases.insert((request,logical),physical.clone());}}
            let owner=self.client.owner()?;
            let peers=(1..participants).map(|rank|json!({"owner":owner,"request":request,"operation":operation,"participant":{"rank":rank,"component":0}})).collect::<Vec<_>>();
            Ok(views.into_iter().zip(names).enumerate().map(|(index,(view,name))|ResourceTensor {view,output_name:Some(name),peer_capabilities:peers.clone(),allocation_index:index}).collect())
    }
    pub(crate) async fn release_tmp_owned(&self,request:u64,streams:HashMap<u32,u64>)->Result<()> {
        self.release_tmp_mode_owned(request,streams,true).await
    }
    pub(crate) async fn release_tmp_mode_owned(&self,request:u64,streams:HashMap<u32,u64>,cancel:bool)->Result<()> {
            self.check()?;let cells={let state=self.state.lock();
                if state.workspace_preparations.contains_key(&request) {return Err(DataFlowError::Busy("workspace preparation is still accepted by the original request owner".into()));}
                let mut cells=state.tmp.iter().filter(|((r,_),_)|*r==request).map(|((_,n),c)|(n.clone(),c.clone())).collect::<Vec<_>>();cells.sort_by(|a,b|a.0.cmp(&b.0));cells};
            self.retire_workspace_anchors_owned(&cells.iter().map(|(_,cell)|cell.clone()).collect::<Vec<_>>(),&streams).await?;
            let mut entries=Vec::with_capacity(cells.len());
            for (_,cell) in &cells {entries.push(cell.lock_async().await);}
            if entries.iter().filter_map(|e|e.as_ref()).any(|e|e.view.views.load(Ordering::Acquire)!=0) {
                let live=cells.iter().zip(entries.iter()).filter_map(|((name,_),entry)|entry.as_ref().and_then(|entry| {
                    let count=entry.view.views.load(Ordering::Acquire);
                    (count!=0).then(||format!("{name}={count}"))
                })).take(16).collect::<Vec<_>>();
                return Err(DataFlowError::Busy(format!("temporary tensors still have live views: request={request} [{}]",live.join(", "))));
            }
            let mut operations=std::collections::HashSet::new();
            let unfinished=entries.iter().filter_map(|e|e.as_ref()).filter(|e|e.access_state==EntryAccess::Writing).map(|e|e.operation).collect::<std::collections::HashSet<_>>();
            if cancel && !unfinished.is_empty() {
                let deadline=Instant::now()+Duration::from_secs(30);
                let mut delay=Duration::from_micros(250);
                loop {match self.rpc_async("tmp",json!({"operation":"cancel_producers","owner":self.client.owner()?,"request":request,"operations":unfinished})).await {
                    Ok(_)=>break,
                    Err(error @ DataFlowError::Busy(_))=> {
                        if Instant::now()>=deadline {return Err(error);}
                        omni_native_runtime::io::sleep(delay).await?;
                        delay=(delay*2).min(Duration::from_millis(10));
                    },
                    Err(error)=>return Err(error),
                }}
            }
            for entry in entries.iter().filter_map(|e|e.as_ref()) {
                let mut access=entry.view.access.lock_async().await;
                if let Some(access)=access.as_mut() {access.finish_async(entry.view.device.and_then(|d|streams.get(&d).copied())).await?;}
                access.take();if entry.access_state!=EntryAccess::Retired {operations.insert(entry.operation);}
            }
            let mut request_already_retired=false;
            for operation in &operations {
                match self.wait_terminal_async(request,*operation,cancel).await {
                    Ok(_)=>{},
                    Err(error @ DataFlowError::Stale(_))=>{
                        let owner=self.client.owner()?;
                        if self.client.observe_request_release_async(owner,request).await
                            .is_ok_and(|receipt|receipt.get("released").and_then(Value::as_bool)==Some(true))
                        {
                            request_already_retired=true;
                            break;
                        }
                        return Err(error);
                    },
                    Err(error)=>return Err(error),
                }
            }
            if !request_already_retired {
                for batch in operations.into_iter().collect::<Vec<_>>().chunks(256) {
                    match self.rpc_async("tmp",json!({"operation":"retire_operations","owner":self.client.owner()?,"request":request,"operations":batch})).await {
                        Ok(_)=>{
                            // A later name-release failure must not replay a retired grant.
                            // Keep cells/names for retry, but remember its confirmed receipt.
                            for entry in entries.iter_mut().filter_map(|entry|entry.as_mut()) {
                                if batch.contains(&entry.operation) {entry.access_state=EntryAccess::Retired;}
                            }
                        },
                        Err(error @ DataFlowError::Stale(_))=>{
                            let owner=self.client.owner()?;
                            if self.client.observe_request_release_async(owner,request).await
                                .is_ok_and(|receipt|receipt.get("released").and_then(Value::as_bool)==Some(true))
                            {
                                request_already_retired=true;
                                break;
                            }
                            return Err(error);
                        },
                        Err(error)=>return Err(error),
                    }
                }
            }
            // Collect aliases after joining the original entry gates: any
            // in-flight publication installs its canonical name before letting
            // go of that producer gate. No eagerly attached snapshot readers.
            let mut names=cells.iter().zip(entries.iter()).filter(|(_,entry)|entry.is_some()).map(|((name,_),_)|name.clone()).collect::<std::collections::BTreeSet<_>>();
            names.extend(self.state.lock().aliases.iter().filter(|((r,_),_)|*r==request).map(|(_,name)|name.clone()));
            let names=names.into_iter().collect::<Vec<_>>();
            if !request_already_retired {
                for batch in names.chunks(256) {
                    match self.rpc_async("tmp",json!({"operation":"release_names","owner":self.client.owner()?,"request":request,"names":batch})).await {
                        Ok(_)=>{},
                        Err(error @ DataFlowError::Stale(_))=>{
                            let owner=self.client.owner()?;
                            if self.client.observe_request_release_async(owner,request).await
                                .is_ok_and(|receipt|receipt.get("released").and_then(Value::as_bool)==Some(true))
                            {
                                break;
                            }
                            return Err(error);
                        },
                        Err(error)=>return Err(error),
                    }
                }
            }
            for entry in &mut entries {entry.take();}
            drop(entries);
            let mut state=self.state.lock();for name in &names {state.tmp.remove(&(request,name.clone()));}
            state.aliases.retain(|(r,_),name|*r!=request || !names.contains(name));Ok(())
    }
    fn output_name(&self,request:u64,name:&str)->String {let state=self.state.lock();if state.tmp.contains_key(&(request,name.into())) {name.into()}else{state.aliases.get(&(request,name.into())).cloned().unwrap_or_else(||name.into())}}
    fn tmp_entries(&self,request:u64,names:&[String])->Result<Vec<EntryCell>> {
        if request==0 || names.is_empty() || names.len()>256 {return Err(invalid("temporary tensor batch identity/count"));}
        let mut unique=std::collections::HashSet::new();if names.iter().any(|n|!unique.insert(n)) {return Err(invalid("duplicate temporary tensor names"));}
        let mut state=self.state.lock();self.check()?;
        Ok(names.iter().map(|name|state.tmp.entry((request,name.clone())).or_insert_with(||Arc::new(ResourceEntryCell::new())).clone()).collect())
    }
    fn rpc(&self,method:&str,request:Value)->Result<Value> {self.client.call(json!({"method":method,"request":request}))}
    fn check(&self)->Result<()> {self.client.owner()?;if self.retirement_started.load(Ordering::Acquire) || self.closed.load(Ordering::Acquire) {Err(DataFlowError::Stopping)}else{Ok(())}}
    fn key(&self,name:&str)->Value {json!({"model":self.model,"revision":self.revision,"tensor":name})}
    fn entry(&self,pool:&str,name:&str)->Result<EntryCell> {
        let mut state=self.state.lock();self.check()?;
        let key=(pool.into(),name.into());
        Ok(state.weights.entry(key).or_insert_with(||Arc::new(ResourceEntryCell::new())).clone())
    }
    fn load_lock(&self,pool:&str)->LockCell {self.load_locks.lock().entry(pool.into()).or_insert_with(||Arc::new(StateMutex::new(None))).clone()}
    fn pool_name(&self,d:&str,weight:bool)->Result<String> {let p=self.pools.get(d).ok_or_else(||invalid("device has no registered resource pools"))?;let name=if weight {&p.weight}else{&p.tmp};if name.is_empty(){return Err(invalid("device has no registered temporary pool"));}Ok(name.clone())}
    async fn mapping_async(&self,pool:&str,d:Option<u32>)->Result<Arc<Mapping>> {
        self.check()?;self.pool_mappings.mapping(pool,d).await
    }

    fn weight_view(&self,pool:&str,d:Option<u32>,layout:&Value,mut access:Access)->Result<Arc<ResourceView>> {
        if d.is_none() {return self.view(pool,d,layout,Arc::new(StateMutex::new(Some(access))),0);}
        let spec:TensorSpec=serde_json::from_value(layout["spec"].clone())?;
        let (address,bytes,retained)=unsafe {match &mut access.backend {
            Backend::Read(grant)=>{let view=grant.views()?[0];(view.address,view.bytes,grant.retain_mappings()?)},
            Backend::Write(grant)=>{let view=grant.views()?[0];(view.address,view.bytes,grant.retain_mappings()?)},
            Backend::Host(_)=>return Err(invalid("device weight requires a CUDA grant")),
        }};
        if layout["allocation"]["bytes"].as_u64()!=Some(bytes as u64) {return Err(invalid("weight grant allocation length mismatch"));}
        spec.validate(bytes)?;
        Ok(Arc::new(ResourceView {allocation_index:0,mapping:None,_retained:Some(retained),address,spec,offset:0,bytes,device:d,
            allocation:layout["allocation"].clone(),
            views:AtomicUsize::new(0),pid:std::process::id(),access:Arc::new(StateMutex::new(Some(access))),read_layout:Mutex::new(None),published_views:Mutex::new(Vec::new()),cache_key:Mutex::new(None)}))
    }
    fn view(&self,pool:&str,d:Option<u32>,layout:&Value,access:Arc<StateMutex<Option<Access>>>,index:usize)->Result<Arc<ResourceView>> {
        omni_native_runtime::task::block_on(self.view_async(pool,d,layout,access,index))
    }
    async fn view_async(&self,pool:&str,d:Option<u32>,layout:&Value,access:Arc<StateMutex<Option<Access>>>,index:usize)->Result<Arc<ResourceView>> {
        let spec:TensorSpec=serde_json::from_value(layout["spec"].clone())?;
        let bytes=layout["allocation"]["bytes"].as_u64().and_then(|v|usize::try_from(v).ok()).ok_or_else(||invalid("resource allocation bytes"))?;
        if access.lock_async().await.as_ref().and_then(|a|a.lengths.get(index)).copied()!=Some(bytes) {return Err(invalid("native grant and resource allocation length mismatch"));}
        let mapping=self.mapping_async(pool,d).await?;
        let mut pool=mapping.pool.lock_async().await;let slot=layout["allocation"]["slot"].as_u64().and_then(|v|usize::try_from(v).ok()).ok_or_else(||invalid("resource allocation slot"))?;
        let offset=slot.checked_mul(pool.page_bytes()).ok_or_else(||invalid("resource allocation offset"))?;
        if offset.checked_add(bytes).is_none_or(|end|end>pool.bytes()) {return Err(invalid("resource allocation outside pool"));}
        let address=unsafe {pool.address()}?.checked_add(offset as u64).ok_or_else(||invalid("resource address overflow"))?;drop(pool);
        spec.validate(bytes)?;
        Ok(Arc::new(ResourceView {allocation_index:index,mapping:Some(mapping),_retained:None,address,spec,offset,bytes,device:d,views:AtomicUsize::new(0),pid:std::process::id(),access,
            allocation:layout["allocation"].clone(),
            read_layout:Mutex::new(layout.get("binding").filter(|v|!v.is_null()).map(|_|layout.clone())),published_views:Mutex::new(Vec::new()),cache_key:Mutex::new(None)}))
    }
    fn wait(&self,request:u64,operation:u64)->Result<Value> {
        self.wait_terminal(request,operation,false)
    }
    fn retire_tmp(&self,request:u64,operations:&[u64])->Result<()> {
        for batch in operations.chunks(256) {
            self.rpc("tmp",json!({"operation":"retire_operations","owner":self.client.owner()?,
                "request":request,"operations":batch}))?;
        }
        Ok(())
    }
    fn wait_and_retire_tmp(&self,request:u64,operation:u64)->Result<Value> {
        let receipt=self.wait(request,operation)?;
        self.retire_tmp(request,&[operation])?;
        Ok(receipt)
    }
    fn wait_terminal(&self,request:u64,operation:u64,cancelled:bool)->Result<Value> {
        omni_native_runtime::task::block_on(self.wait_terminal_async(request,operation,cancelled))
    }
    async fn wait_terminal_async(&self,request:u64,operation:u64,cancelled:bool)->Result<Value> {
        let owner=self.client.owner()?;
        loop {
            let result=self.client.observe_operations_async(owner,request,&[operation]).await?;
            let status=result["operations"].as_array().and_then(|v|v.iter().find(|v|v["operation"].as_u64()==Some(operation))).ok_or_else(||invalid("resource operation missing"))?["status"].clone();
            if let Some(terminal)=Self::terminal_status_from_value(status,cancelled)? {
                return Ok(terminal);
            }
        }
    }
    fn terminal_status_from_value(status:Value,cancelled:bool)->Result<Option<Value>> {
        match status["state"].as_str() {
            Some("tensor_ready"|"pool_closed")=>Ok(Some(status)),
            Some("cancelled") if cancelled=>Ok(Some(status)),
            Some("cancelled")=>Err(DataFlowError::Cancelled),
            Some("queued"|"waiting_capacity"|"waiting_dependencies"|"running"|"cancel_requested")=>Ok(None),
            _=>Err(DataFlowError::Transfer(status.to_string())),
        }
    }
    fn terminal_status_from_reply(reply:&Value,operation:u64,cancelled:bool)->Result<Option<Value>> {
        let Some(status)=reply["operations"].as_array()
            .and_then(|v|v.iter().find(|v|v["operation"].as_u64()==Some(operation)))
            .map(|v|v["status"].clone()) else {return Ok(None);};
        Self::terminal_status_from_value(status,cancelled)
    }
    async fn rpc_async(&self,method:&str,request:Value)->Result<Value> {
        self.client.call_async(json!({"method":method,"request":request})).await
    }
    fn borrow_weight(&self,pool:&str,name:&str,d:Option<u32>,layout:Value)->Result<Entry> {
        let key=self.key(name);
        let mut attempt=RequestAttempt::new(&self.client)?;let request=attempt.request;let operation=self.client.next_operation_id(request)?;
        self.rpc("cpu_weight",json!({"operation":"borrow_tensor","owner":self.client.owner()?,"request":request,"operation_id":operation,"key":key,"pool":pool,"spec":layout["spec"]}))?;
        let access=Access::attach(&self.client,request,operation,d,true)?;let view=self.weight_view(pool,d,&layout,access)?;
        attempt.retain();Ok(Entry {view,request,operation,access_state:EntryAccess::Reading,key,pool:pool.into()})
    }

}
#[pymethods]
impl NativeResources {
    #[pyo3(signature=(allocation,view,inline,target,default_cuda=None))]
    fn bind_input_projection(&self,py:Python<'_>,allocation:Py<PyAny>,view:Py<PyAny>,inline:Py<PyAny>,target:String,default_cuda:Option<u32>)->PyResult<Py<input_projection::InputProjection>> {
        input_projection::bind_input_projection(self,py,allocation,view,inline,target,default_cuda)
    }
    /// Bind actual exception identities once, alongside the native services.
    fn physical_failure_types(&self,py:Python<'_>)->(Vec<Py<PyAny>>,Vec<Py<PyAny>>) {
        (vec![py.get_type::<crate::client::NativeQuarantined>().into_any().unbind(),
              py.get_type::<omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed>().into_any().unbind()],
         vec![py.get_type::<crate::client::NativeCancelled>().into_any().unbind(),
              py.get_type::<crate::client::NativeOperationFailed>().into_any().unbind()])
    }

    /// Register a serving controller under this native resource lifetime.
    fn create_serving_request(&self,py:Python<'_>,declaration_json:&str)->PyResult<u64> {
        let declaration=serde_json::from_str(declaration_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        py.without_gil(||omni_native_runtime::task::block_on(self.create_serving_request_owned(declaration))).map_err(error)
    }
    fn create_serving_request_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        declaration_json:&str)->PyResult<Py<PyAny>> {
        let declaration=serde_json::from_str(declaration_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.create_serving_request_owned(declaration).await},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    fn alloc_shared_weight_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,name:String,spec_json:&str,device_name:String)->PyResult<Py<PyAny>> {
        let spec:TensorSpec=serde_json::from_str(spec_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.alloc_shared_weight_owned(&name,spec,&device_name).await},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    #[pyo3(signature=(event_loop,port,name,device_name,stream=None))]
    fn mark_shared_weight_loaded_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,name:String,device_name:String,stream:Option<u64>)->PyResult<Py<PyAny>> {
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.mark_shared_weight_loaded_owned(&name,&device_name,stream).await},
            |(),py|Ok(py.None()),error,||Ok(()))
    }
    #[pyo3(signature=(event_loop,port,device,owner_id,timeout=1800.0))]
    fn acquire_device_load_lock_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,device:String,owner_id:String,timeout:f64)->PyResult<Py<PyAny>> {
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.acquire_weight_load_lock_owned(&device,&owner_id,timeout).await},
            |(),py|Ok(py.None()),error,||Ok(()))
    }
    fn release_device_load_lock_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,device:String,owner_id:String)->PyResult<Py<PyAny>> {
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.release_weight_load_lock_owned(&device,&owner_id).await},
            |(),py|Ok(py.None()),error,||Ok(()))
    }
    fn select_input_replicas(&self,py:Python<'_>,items:Vec<(String,Option<String>,Option<i64>)>,target:&str)->Vec<usize> {
        py.without_gil(|| {
            use omni_flow_data_flow_v2::sdk::input::{Replica,select_replicas};
            let replicas=items.iter().map(|(device,group,index)|Replica {
                device,group:group.as_deref(),index:*index}).collect::<Vec<_>>();
            select_replicas(&replicas,target)
        })
    }
    fn capture_graph_outputs<'py>(&self,py:Python<'py>,values:&Bound<'py,pyo3::types::PyAny>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        // Native batch results already carry graph-output/v1. Do not recreate
        // Python AllocationInfo DTOs just to capture them a second time.
        if let Ok(capsule)=values.downcast::<pyo3::types::PyCapsule>() {
            omni_native_runtime::bindings::service_abi::import_capsule(capsule)?;
            return Ok(capsule.clone());
        }
        let values=values.downcast::<pyo3::types::PyDict>()?;
        self.check().map_err(error)?;
        let publication=wrapping::Publication::capture(py,values,self.clone())?;
        pyo3::types::PyCapsule::new_with_destructor(py,
            omni_native_runtime::service_abi::ExportedService::new(Arc::new(publication)),
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    fn capture_batch_graph_outputs<'py>(&self,py:Python<'py>,values:&Bound<'py,pyo3::types::PyDict>,
        name:&str,targets:&Bound<'py,pyo3::types::PyDict>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        self.check().map_err(error)?;
        let request=self.client.resolve_named_request(name,None).map_err(error)?;
        let resolved=pyo3::types::PyDict::new(py);
        for (dispatch,identity) in targets.iter() {
            let (session,name)=identity.extract::<(String,String)>()?;
            resolved.set_item(dispatch,self.client.resolve_named_request(&name,Some(&session)).map_err(error)?)?;
        }
        let publication=wrapping::GroupPublication::capture(py,values,&resolved,request,self.clone())?;
        pyo3::types::PyCapsule::new_with_destructor(py,
            omni_native_runtime::service_abi::ExportedService::new(Arc::new(publication)),
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    fn handoff_output_groups_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        request:u64,values:&Bound<'_,pyo3::types::PyDict>,targets:&Bound<'_,pyo3::types::PyDict>)->PyResult<Py<PyAny>> {
        let handoff=wrapping::Handoff::capture(py,values,targets,request,self)?;
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            handoff.finish(self.clone()),|value,py|wrapping::groups_into_python(py,value),error,||Ok(()))
    }
    fn wrap_output_groups(&self,py:Python<'_>,values:&Bound<'_,pyo3::types::PyDict>)->PyResult<Py<PyAny>> {
        let groups=wrapping::Groups::capture(py,values)?;let owner=self.clone();
        let result=py.without_gil(||omni_native_runtime::task::block_on(groups.finish(owner))).map_err(error)?;
        wrapping::groups_into_python(py,result)
    }
    fn wrap_output_groups_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,values:&Bound<'_,pyo3::types::PyDict>)->PyResult<Py<PyAny>> {
        let groups=wrapping::Groups::capture(py,values)?;let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            groups.finish(owner),|value,py|wrapping::groups_into_python(py,value),error,||Ok(()))
    }
    fn wrap_outputs(&self,py:Python<'_>,values:&Bound<'_,pyo3::types::PyDict>)->PyResult<Py<PyAny>> {
        let batch=wrapping::Batch::capture(py,values)?;let owner=self.clone();
        let result=py.without_gil(||omni_native_runtime::task::block_on(batch.finish(owner))).map_err(error)?;
        wrapping::into_python(py,result)
    }
    fn wrap_outputs_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,values:&Bound<'_,pyo3::types::PyDict>)->PyResult<Py<PyAny>> {
        let batch=wrapping::Batch::capture(py,values)?;let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            batch.finish(owner),|value,py|wrapping::into_python(py,value),error,||Ok(()))
    }
    fn export_output_service<'py>(&self,py:Python<'py>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        self.check().map_err(error)?;
        pyo3::types::PyCapsule::new_with_destructor(py,omni_native_runtime::service_abi::ExportedService::new(Arc::new(output::OutputService(self.clone()))),
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    fn export_input_service<'py>(&self,py:Python<'py>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        self.check().map_err(error)?;
        pyo3::types::PyCapsule::new_with_destructor(py,omni_native_runtime::service_abi::ExportedService::new(Arc::new(input::InputService(self.clone()))),
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    fn prepare_inputs(&self,py:Python<'_>,request:u64,parameters_json:&str,targets_json:&str)->PyResult<String> {
        py.without_gil(|| {
            let parameters=serde_json::from_str(parameters_json)?;let targets=serde_json::from_str(targets_json)?;
            omni_native_runtime::task::block_on(self.prepare_inputs_owned(request,parameters,targets)).and_then(|v|Ok(serde_json::to_string(&v)?))
        }).map_err(error)
    }
    fn prepare_inputs_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64,parameters_json:String,targets_json:String)->PyResult<Py<PyAny>> {
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {
                let parameters=serde_json::from_str(&parameters_json)?;let targets=serde_json::from_str(&targets_json)?;
                owner.prepare_inputs_owned(request,parameters,targets).await.and_then(|v|Ok(serde_json::to_string(&v)?))
            },|value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }

    #[pyo3(signature=(event_loop,port,request,parameters_json,targets_json,streams_json,managed_cleanup=false))]
    fn receive_inputs_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        request:u64,parameters_json:String,targets_json:String,streams_json:String,managed_cleanup:bool)->PyResult<Py<PyAny>> {
        let streams=serde_json::from_str(&streams_json).map_err(|failure|error(failure.into()))?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.receive_inputs_owned(request,parameters_json,targets_json,streams,managed_cleanup).await},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),
            input_cleanup::InputFailure::into_python,||Ok(()))
    }

    fn export_known_outputs_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64,names:Vec<String>,views_json:&str,device_name:String)->PyResult<Py<PyAny>> {
        let views=serde_json::from_str(views_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.export_known_outputs_owned(request,names,views,&device_name).await},|value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    fn get_outputs(&self,py:Python<'_>,request:u64,names:Vec<String>,device_name:&str)->PyResult<Vec<ResourceTensor>> {
        py.without_gil(||omni_native_runtime::task::block_on(self.get_outputs_owned(request,names,device_name))).map_err(error)
    }
    fn get_outputs_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64,names:Vec<String>,device_name:String)->PyResult<Py<PyAny>> {
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.get_outputs_owned(request,names,&device_name).await},
            |values,py|{let values=values.into_iter().map(|v|Py::new(py,v)).collect::<PyResult<Vec<_>>>()?;Ok(pyo3::types::PyList::new(py,values)?.unbind().into_any())},error,||Ok(()))
    }
    fn describe_outputs(&self,py:Python<'_>,request:u64,names:Vec<String>)->PyResult<String> {
        py.without_gil(||omni_native_runtime::task::block_on(self.describe_outputs_owned(request,names))).map_err(error)
    }
    fn describe_outputs_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64,names:Vec<String>)->PyResult<Py<PyAny>> {
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.describe_outputs_owned(request,names).await},|value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    fn get_output_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64,name:String,device_name:String)->PyResult<Py<PyAny>> {

        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.get_output_owned(request,&name,&device_name).await},|value,py|Ok(Py::new(py,value)?.into_any()),error,||Ok(()))
    }
    fn get_input_views(&self,py:Python<'_>,sources_json:String)->PyResult<Py<PyAny>> {
        let owner=self.clone();
        let values=py.without_gil(||omni_native_runtime::task::block_on(input_views::resolve(owner,sources_json))).map_err(error)?;
        input_views::into_python(values,py)
    }
    fn get_input_views_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,sources_json:String)->PyResult<Py<PyAny>> {
        input_views::start(self.clone(),py,event_loop,port,sources_json)
    }
    #[pyo3(signature=(event_loop,port,request,names,stream=None))]
    fn finish_outputs_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        request:u64,names:Vec<String>,stream:Option<u64>)->PyResult<Py<PyAny>> {
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            let mut seen=std::collections::HashSet::new();
            let results=omni_native_runtime::task::collect_bounded(names.into_iter().filter(|name|seen.insert(name.clone())).map(|name| {
                let owner=&owner;async move {owner.finish_output_owned(request,&name,stream).await.map_err(error)}
            }),std::num::NonZeroUsize::new(8).unwrap()).await;
            crate::sequence_cleanup::combined("output completion failed",results.into_iter().filter_map(|result|result.err()).collect())
        },|(),py|Ok(py.None()),|error|error,||Ok(()))
    }
    #[pyo3(signature=(event_loop,port,request,name,stream=None))]
    fn finish_output_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64,name:String,stream:Option<u64>)->PyResult<Py<PyAny>> {

        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.finish_output_owned(request,&name,stream).await},|(),py|Ok(py.None()),error,||Ok(()))
    }

    #[pyo3(signature=(request,name,key,device_name,spec_json=None))]
    fn query_output(&self,py:Python<'_>,request:u64,name:&str,key:&str,device_name:&str,spec_json:Option<&str>)->PyResult<(Option<ResourceTensor>,String)> {
        let spec=spec_json.map(serde_json::from_str::<TensorSpec>).transpose().map_err(|e|PyValueError::new_err(e.to_string()))?;
        py.without_gil(||omni_native_runtime::task::block_on(self.query_output_owned(request,name,key,device_name,spec))).map_err(error)
    }
    #[pyo3(signature=(event_loop,port,request,name,key,device_name,spec_json=None))]
    fn query_output_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64,name:String,key:String,device_name:String,spec_json:Option<&str>)->PyResult<Py<PyAny>> {
        let spec=spec_json.map(serde_json::from_str::<TensorSpec>).transpose().map_err(|e|PyValueError::new_err(e.to_string()))?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.query_output_owned(request,&name,&key,&device_name,spec).await},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    #[pyo3(signature=(address,spec_json,device_name,stream=None))]
    fn export_output(&self,py:Python<'_>,address:u64,spec_json:&str,device_name:&str,stream:Option<u64>)->PyResult<Option<String>> {
        let requested:TensorSpec=serde_json::from_str(spec_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        py.without_gil(||omni_native_runtime::task::block_on(self.export_output_owned(address,requested,device_name,stream))).map_err(error)
    }
    #[pyo3(signature=(event_loop,port,address,spec_json,device_name,stream=None))]
    fn export_output_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,address:u64,spec_json:&str,device_name:String,stream:Option<u64>)->PyResult<Py<PyAny>> {
        let requested:TensorSpec=serde_json::from_str(spec_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.export_output_owned(address,requested,&device_name,stream).await},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    /// Describe completed receive-side copies by their known request/name.
    /// Unlike producer-side export_output, no address discovery or scan of
    /// unrelated requests is needed. get_output retains the actual read grant.
    fn export_known_outputs(&self,py:Python<'_>,request:u64,names:Vec<String>,views_json:&str,device_name:&str)->PyResult<String> {
        let views:Vec<TensorSpec>=serde_json::from_str(views_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        py.without_gil(||omni_native_runtime::task::block_on(self.export_known_outputs_owned(request,names,views,device_name))).map_err(error)
    }

    fn transfer_outputs(&self,py:Python<'_>,request:u64,targets_json:&str,moving:bool)->PyResult<String> {
        let targets:Value=serde_json::from_str(targets_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        py.without_gil(||omni_native_runtime::task::block_on(self.transfer_outputs_owned(request,targets,moving))).map_err(error)
    }
    fn transfer_outputs_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64,targets_json:&str,moving:bool)->PyResult<Py<PyAny>> {
        let targets:Value=serde_json::from_str(targets_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.transfer_outputs_owned(request,targets,moving).await},|value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    fn handoff_request(&self,py:Python<'_>,request:u64,targets:Vec<u64>)->PyResult<()> {
        py.without_gil(||omni_native_runtime::task::block_on(self.handoff_request_owned(request,targets))).map_err(error)
    }
    fn handoff_request_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64,targets:Vec<u64>)->PyResult<Py<PyAny>> {
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.handoff_request_owned(request,targets).await},|(),py|Ok(py.None()),error,||Ok(()))
    }
    fn copy_outputs(&self,py:Python<'_>,request:u64,source_owner_json:&str,source_request:u64,names_json:&str,device_name:&str)->PyResult<String> {
        let source:omni_flow_data_flow_v2::lifecycle::OwnerToken=serde_json::from_str(source_owner_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let names:Vec<(String,String)>=serde_json::from_str(names_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        py.without_gil(|| {self.check()?;let operation=self.client.next_operation_id(request)?;let pool=self.pool_name(device_name,false)?;
            self.rpc("tmp",json!({"operation":"copy_tensors","owner":self.client.owner()?,"request":request,"operation_id":operation,"source":source,"source_request":source_request,"names":names,"pool":pool}))?;
            self.wait_and_retire_tmp(request,operation).map(|v|v.to_string())
        }).map_err(error)
    }
    fn describe_output(&self,py:Python<'_>,request:u64,name:&str)->PyResult<String> {
        py.without_gil(||omni_native_runtime::task::block_on(self.describe_output_owned(request,name))).map_err(error)
    }
    fn describe_output_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64,name:String)->PyResult<Py<PyAny>> {
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.describe_output_owned(request,&name).await},|value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    fn prepare_external_outputs(&self,py:Python<'_>,request:u64,names:Vec<String>,specs_json:&str,device_name:&str)->PyResult<String> {
        let specs:Vec<TensorSpec>=serde_json::from_str(specs_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        py.without_gil(||omni_native_runtime::task::block_on(self.prepare_external_outputs_owned(request,names,specs,device_name,1))).map_err(error)
    }
    #[pyo3(signature=(event_loop,port,request,names,specs_json,device_name,serving_request=None,serving_epoch=None))]
    fn prepare_external_outputs_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64,names:Vec<String>,specs_json:&str,device_name:String,
        serving_request:Option<u64>,serving_epoch:Option<u64>)->PyResult<Py<PyAny>> {
        let specs:Vec<TensorSpec>=serde_json::from_str(specs_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let serving=self.serving_borrow(serving_request,serving_epoch)?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.prepare_external_outputs_serving_owned(request,names,specs,&device_name,1,serving).await},
            |value,py|Ok(serde_json::to_string(&value).map_err(|e|error(e.into()))?.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    #[pyo3(signature=(event_loop,port,request,layouts_json,serving_request=None,serving_epoch=None))]
    fn prepare_external_workspaces_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        request:u64,layouts_json:&str,serving_request:Option<u64>,serving_epoch:Option<u64>)->PyResult<Py<PyAny>> {
        let layouts=serde_json::from_str(layouts_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let serving=self.serving_borrow(serving_request,serving_epoch)?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.prepare_workspaces_owned(request,layouts,serving).await},
            |owners,py|Ok(owners.into_iter().map(|owner|Py::new(py,owner)).collect::<PyResult<Vec<_>>>()?.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    #[pyo3(signature=(event_loop,port,request,names,specs_json,device_name,participants,serving_request=None,serving_epoch=None))]
    fn prepare_external_workspace_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        request:u64,names:Vec<String>,specs_json:&str,device_name:String,participants:usize,
        serving_request:Option<u64>,serving_epoch:Option<u64>)->PyResult<Py<PyAny>> {
        let specs:Vec<TensorSpec>=serde_json::from_str(specs_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let serving=self.serving_borrow(serving_request,serving_epoch)?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.prepare_workspace_owned(request,names,specs,device_name,participants,serving).await},
            |value,py|Ok(Py::new(py,value)?.into_any()),error,||Ok(()))
    }
    #[pyo3(signature=(event_loop,port,request,inputs,device_name,consumers,stream=None,serving_request=None,serving_epoch=None))]
    fn borrow_prepared_input_readers_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        request:u64,inputs:Vec<(Py<ResourceTensor>,u64,String)>,device_name:String,consumers:usize,stream:Option<u64>,
        serving_request:Option<u64>,serving_epoch:Option<u64>)->PyResult<Py<PyAny>> {
        let serving=self.serving_borrow(serving_request,serving_epoch)?;
        let inputs=capture_prepared_inputs(py,inputs)?;let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.borrow_prepared_input_readers_owned(request,inputs,device_name,consumers,stream,serving).await},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    fn prepare_external_readers(&self,py:Python<'_>,bundle_json:&str)->PyResult<String> {
        let bundle:ExternalOutputs=serde_json::from_str(bundle_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        py.without_gil(||omni_native_runtime::task::block_on(self.prepare_external_readers_owned(bundle))).map_err(error)
    }
    fn prepare_external_readers_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,bundle_json:&str)->PyResult<Py<PyAny>> {
        let bundle:ExternalOutputs=serde_json::from_str(bundle_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.prepare_external_readers_owned(bundle).await}, |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    fn prepare_external_readers_batch(&self,py:Python<'_>,bundles_json:&str)->PyResult<String> {
        let bundles:Vec<ExternalOutputs>=serde_json::from_str(bundles_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        py.without_gil(||omni_native_runtime::task::block_on(self.prepare_external_readers_batch_owned(bundles))).map_err(error)
    }
    #[pyo3(signature=(event_loop,port,bundles_json,serving_request=None,serving_epoch=None))]
    fn prepare_external_readers_batch_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,bundles_json:&str,
        serving_request:Option<u64>,serving_epoch:Option<u64>)->PyResult<Py<PyAny>> {
        let bundles:Vec<ExternalOutputs>=serde_json::from_str(bundles_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let serving=self.serving_borrow(serving_request,serving_epoch)?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.prepare_external_readers_batch_serving_owned(bundles,serving).await},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    fn await_external_outputs(&self,py:Python<'_>,bundle_json:&str)->PyResult<String> {
        let bundle:ExternalOutputs=serde_json::from_str(bundle_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        py.without_gil(||omni_native_runtime::task::block_on(self.await_external_outputs_owned(bundle))).map_err(error)
    }
    fn await_external_outputs_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,bundle_json:&str)->PyResult<Py<PyAny>> {
        let bundle:ExternalOutputs=serde_json::from_str(bundle_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.await_external_outputs_owned(bundle).await}, |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    fn release_external_outputs(&self,py:Python<'_>,bundle_json:&str)->PyResult<()> {
        let bundle:ExternalOutputs=serde_json::from_str(bundle_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        py.without_gil(||omni_native_runtime::task::block_on(self.release_external_outputs_owned(bundle))).map_err(error)
    }
    fn release_external_outputs_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,bundle_json:&str)->PyResult<Py<PyAny>> {
        let bundle:ExternalOutputs=serde_json::from_str(bundle_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.release_external_outputs_owned(bundle).await}, |(),py|Ok(py.None()),error,||Ok(()))
    }
    fn release_external_outputs_batch(&self,py:Python<'_>,bundles_json:&str)->PyResult<Vec<Py<PyAny>>> {
        let bundles:Vec<ExternalOutputs>=serde_json::from_str(bundles_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let errors=py.without_gil(||omni_native_runtime::task::block_on(self.release_external_outputs_batch_owned(bundles)));
        Ok(errors.into_iter().map(|e|error(e).into_value(py).into_any()).collect())
    }
    fn release_external_outputs_batch_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,bundles_json:&str)->PyResult<Py<PyAny>> {
        let bundles:Vec<ExternalOutputs>=serde_json::from_str(bundles_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {Ok::<_,DataFlowError>(owner.release_external_outputs_batch_owned(bundles).await)},
            |errors,py|Ok(errors.into_iter().map(|e|error(e).into_value(py).into_any()).collect::<Vec<_>>().into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    fn create_output_batch(&self,py:Python<'_>,outputs_json:&str)->PyResult<Vec<ResourceTensor>> {
        let outputs=serde_json::from_str(outputs_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        py.without_gil(||omni_native_runtime::task::block_on(self.create_output_batch_owned(outputs))).map_err(error)
    }
    fn create_output_batch_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,outputs_json:&str)->PyResult<Py<PyAny>> {
        let outputs=serde_json::from_str(outputs_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.create_output_batch_owned(outputs).await},
            |values,py|values.into_pyobject(py).map(|value|value.into_any().unbind()),error,||Ok(()))
    }
    fn prepare_output_groups_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        request:u64,groups_json:&str,workers:usize)->PyResult<Py<PyAny>> {
        let groups:Vec<prepared_output::PreparedGroupSpec>=serde_json::from_str(groups_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.prepare_output_groups_owned(request,groups,workers).await},
            |values,py|values.into_pyobject(py).map(|value|value.into_any().unbind()),error,||Ok(()))
    }
    #[pyo3(signature=(request,names,specs_json,device_name,participants=1))]
    fn create_outputs(&self,py:Python<'_>,request:u64,names:Vec<String>,specs_json:&str,device_name:&str,participants:usize)->PyResult<Vec<ResourceTensor>> {
        let specs:Vec<TensorSpec>=serde_json::from_str(specs_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        py.without_gil(||omni_native_runtime::task::block_on(self.create_outputs_owned(request,names,specs,device_name,participants))).map_err(error)
    }
    #[pyo3(signature=(event_loop,port,request,names,specs_json,device_name,participants=1))]
    fn create_outputs_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64,names:Vec<String>,specs_json:&str,device_name:String,participants:usize)->PyResult<Py<PyAny>> {
        let specs:Vec<TensorSpec>=serde_json::from_str(specs_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.create_outputs_owned(request,names,specs,&device_name,participants).await},
            |views,py|Ok(views.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    /// All outputs from the same batch are committed together after one fence.
    #[pyo3(signature=(request,name,stream=None))]
    fn finish_output(&self,py:Python<'_>,request:u64,name:&str,stream:Option<u64>)->PyResult<()> {
        py.without_gil(||omni_native_runtime::task::block_on(self.finish_output_owned(request,name,stream))).map_err(error)
    }

    fn publish_output(&self,py:Python<'_>,request:u64,name:&str,key:&str,aux_json:&str)->PyResult<()> {
        let aux:Value=serde_json::from_str(aux_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        py.without_gil(||omni_native_runtime::task::block_on(self.publish_output_owned(request,name,key,aux))).map_err(error)
    }
    fn publish_output_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64,name:String,key:String,aux_json:&str)->PyResult<Py<PyAny>> {
        let aux:Value=serde_json::from_str(aux_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.publish_output_owned(request,&name,&key,aux).await},
            |(),py|Ok(py.None()),error,||Ok(()))
    }
    fn get_output(&self,py:Python<'_>,request:u64,name:&str,device_name:&str)->PyResult<ResourceTensor> {
        py.without_gil(||omni_native_runtime::task::block_on(self.get_output_owned(request,name,device_name))).map_err(error)
    }

    fn release_tmp(&self,py:Python<'_>,request:u64,streams_json:&str)->PyResult<()> {
        let streams:HashMap<u32,u64>=serde_json::from_str(streams_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        py.without_gil(||omni_native_runtime::task::block_on(self.release_tmp_owned(request,streams))).map_err(error)
    }
    fn release_tmp_async(&self,py:Python<'_>,request:u64,streams_json:&str,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        self.check().map_err(error)?;
        let streams=serde_json::from_str(streams_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.release_tmp_owned(request,streams).await},
            |(),py|Ok(py.None()),error,||Ok(()))
    }
    #[pyo3(signature=(device,owner_id,timeout=1800.0))]
    fn acquire_device_load_lock(&self,py:Python<'_>,device:&str,owner_id:&str,timeout:f64)->PyResult<()> {
        let pool=self.pool_name(device,true).map_err(error)?;
        if owner_id.is_empty() || !timeout.is_finite() || timeout<0.0 {return Err(PyValueError::new_err("load lock owner/timeout"));}
        py.without_gil(|| {
            let deadline=Instant::now()+Duration::from_secs_f64(timeout);
            let cell=self.load_lock(&pool);
            loop {self.check()?;let mut held_lock=cell.lock();
                if let Some((scope,held,_))=held_lock.as_ref() {if *scope==self.load_scope && held==owner_id {return Ok(());}}
                else {match self.rpc("cpu_weight",json!({"operation":"acquire_tensor_load_lock","owner":self.client.owner()?,"pool":pool})) {
                    Ok(response)=> {*held_lock=Some((self.load_scope,owner_id.into(),response["token"].clone()));return Ok(())},Err(DataFlowError::Busy(_))=>{},Err(e)=>return Err(e),
                }}
                drop(held_lock);if Instant::now()>=deadline {return Err(DataFlowError::Busy("device load lock deadline".into()));}std::thread::sleep(Duration::from_millis(5));
            }
        }).map_err(error)
    }
    fn release_device_load_lock(&self,py:Python<'_>,device:&str,owner_id:&str)->PyResult<()> {
        py.without_gil(|| {let pool=self.pool_name(device,true)?;self.check()?;let cell=self.load_lock(&pool);let mut held_lock=cell.lock();
            let (scope,held,token)=held_lock.as_ref().ok_or_else(||invalid("device load lock is not held"))?;
            if *scope!=self.load_scope || held!=owner_id {return Err(invalid("device load lock owner mismatch"));}
            self.rpc("cpu_weight",json!({"operation":"release_tensor_load_lock","token":token,"pool":pool}))?;held_lock.take();Ok(())
        }).map_err(error)
    }
    fn alloc_shared_weight(&self,py:Python<'_>,name:&str,spec_json:&str,device_name:&str)->PyResult<(ResourceTensor,bool)> {
        let spec:TensorSpec=serde_json::from_str(spec_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        py.without_gil(|| {
            let pool=self.pool_name(device_name,true)?;let d=device(device_name)?;self.check()?;let cell=self.entry(&pool,name)?;let mut cached=cell.lock();self.check()?;
            if let Some(entry)=cached.as_ref() {
                if entry.view.spec!=spec {return Err(invalid("shared weight layout mismatch"));}
                return Ok((ResourceTensor {view:entry.view.clone(),output_name:None,peer_capabilities:vec![],allocation_index:0},!entry.access_state.is_reading()));
            }
            let key=self.key(name);
            let layout=self.rpc("cpu_weight",json!({"operation":"lookup_tensor","key":key,"pool":pool}))?;
            if !layout.is_null() {
                let actual:TensorSpec=serde_json::from_value(layout["spec"].clone())?;if actual!=spec {return Err(invalid("shared weight layout mismatch"));}
                let entry=self.borrow_weight(&pool,name,d,layout)?;let view=entry.view.clone();*cached=Some(entry);return Ok((ResourceTensor {view,output_name:None,peer_capabilities:vec![],allocation_index:0},false));
            }
            let lock=self.load_lock(&pool);let held_lock=lock.lock();
            let (scope,_,token)=held_lock.as_ref().ok_or_else(||invalid("acquire the per-device load lock before allocating weights"))?;
            if *scope!=self.load_scope {return Err(invalid("device load lock scope mismatch"));}
            let token=token.clone();
            let mut attempt=RequestAttempt::new(&self.client)?;let request=attempt.request;let operation=self.client.next_operation_id(request)?;
            let ticket=self.rpc("cpu_weight",json!({"operation":"begin_tensor","token":token,"key":key,"pool":pool,"spec":spec}))?["ticket"].clone();
            let mut loading=WeightAttempt {client:self.client.clone(),key:key.clone(),pool:pool.clone(),ticket:ticket.clone(),armed:true};
            self.rpc("cpu_weight",json!({"operation":"submit_tensor","owner":self.client.owner()?,"request":request,"operation_id":operation,"key":key,"pool":pool,"ticket":ticket,"spec":spec}))?;
            // Once admitted the canonical TensorWork owns abort-after-fence.
            loading.armed=false;
            let layout=self.rpc("cpu_weight",json!({"operation":"producer_layout","owner":self.client.owner()?,"request":request,"operation_id":operation}))?["views"][0].clone();
            let access=Access::attach(&self.client,request,operation,d,false)?;let view=self.weight_view(&pool,d,&layout,access)?;
            *cached=Some(Entry {view:view.clone(),request,operation,access_state:EntryAccess::Writing,key,pool});
            attempt.retain();
            Ok((ResourceTensor {view,output_name:None,peer_capabilities:vec![],allocation_index:0},true))
        }).map_err(error)
    }
    #[pyo3(signature=(name,device_name,stream=None))]
    fn mark_shared_weight_loaded(&self,py:Python<'_>,name:&str,device_name:&str,stream:Option<u64>)->PyResult<()> {
        py.without_gil(|| {
            let pool=self.pool_name(device_name,true)?;self.check()?;let cell=self.entry(&pool,name)?;let mut cached=cell.lock();self.check()?;
            let entry=cached.as_mut().ok_or_else(||invalid("weight has no local producer"))?;
            if entry.access_state.is_reading() {return Ok(());}
            let mut access=entry.view.access.lock();access.as_mut().ok_or_else(||invalid("weight producer closed"))?.finish(stream)?;
            self.wait(entry.request,entry.operation)?;
            let operation=self.client.next_operation_id(entry.request)?;
            self.rpc("cpu_weight",json!({"operation":"borrow_tensor","owner":self.client.owner()?,"request":entry.request,"operation_id":operation,"key":entry.key,"pool":entry.pool,"spec":entry.view.spec}))?;
            *access=Some(Access::attach(&self.client,entry.request,operation,entry.view.device,true)?);
            entry.operation=operation;entry.access_state=EntryAccess::Reading;Ok(())
        }).map_err(error)
    }
    fn get_shared_weight(&self,py:Python<'_>,name:&str,device_name:&str)->PyResult<Option<ResourceTensor>> {
        py.without_gil(|| {
            let pool=self.pool_name(device_name,true)?;let d=device(device_name)?;self.check()?;let cell=self.entry(&pool,name)?;let mut cached=cell.lock();self.check()?;
            if let Some(entry)=cached.as_ref() {return Ok(entry.access_state.is_reading().then(||ResourceTensor {view:entry.view.clone(),output_name:None,peer_capabilities:vec![],allocation_index:0}));}
            let key=self.key(name);
            let layout=self.rpc("cpu_weight",json!({"operation":"lookup_tensor","key":key,"pool":pool}))?;
            if layout.is_null() {return Ok(None);}let entry=self.borrow_weight(&pool,name,d,layout)?;let view=entry.view.clone();*cached=Some(entry);Ok(Some(ResourceTensor {view,output_name:None,peer_capabilities:vec![],allocation_index:0}))
        }).map_err(error)
    }
    #[pyo3(signature=(scope_prefix,device_name,keep_prefix=None,keep_names=None))]
    fn reconcile_shared_weights(&self,py:Python<'_>,scope_prefix:&str,device_name:&str,keep_prefix:Option<&str>,keep_names:Option<Vec<String>>)->PyResult<(usize,usize)> {
        py.without_gil(|| {
            let pool=self.pool_name(device_name,true)?;
            self.check()?;
            let lock=self.load_lock(&pool);
            let held_lock=lock.lock();
            let (scope,_,token)=held_lock.as_ref().ok_or_else(||invalid("acquire the per-device load lock before reconciling weights"))?;
            if *scope!=self.load_scope {return Err(invalid("device load lock scope mismatch"));}
            let mut req=json!({
                "operation":"reconcile_tensor_prefix",
                "token":token,
                "pool":pool,
                "scope_prefix":scope_prefix,
                "keep_prefix":keep_prefix,
            });
            let keep_set=keep_names.as_ref().map(|items|items.iter().cloned().collect::<std::collections::HashSet<String>>());
            if let Some(names)=keep_names {
                req["keep_names"]=json!(names);
            }
            let response=self.rpc("cpu_weight",req)?;
            let evicted=response["evicted"].as_u64().unwrap_or(0) as usize;
            let kept=response["kept"].as_u64().unwrap_or(0) as usize;
            if evicted>0 {
                let mut state=self.state.lock();
                state.weights.retain(|(entry_pool,name),_| {
                    entry_pool!=&pool
                        || (!scope_prefix.is_empty() && !name.starts_with(scope_prefix))
                        || keep_prefix.is_some_and(|keep| name.starts_with(keep))
                        || keep_set.as_ref().is_some_and(|names| names.contains(name))
                });
            }
            Ok((evicted,kept))
        }).map_err(error)
    }
    fn manager_close_service<'py>(&self,py:Python<'py>,models:&Bound<'_,pyo3::types::PyDict>,tensors:&Bound<'_,pyo3::types::PyDict>,capacity_request:u64,streams_json:&str)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        // Keep the SDK inventories alive, but snapshot their native owners
        // only when the Rust Role reaches this action after all request drains.
        // A request admitted before stop may still register a model mapping.
        let models=Arc::new(models.clone().unbind());let tensors=Arc::new(tensors.clone().unbind());
        let streams=streams_json.to_owned();let owner=self.clone();
        let service=omni_native_runtime::close_service::export(Arc::new(move || {
            let owner=owner.clone();let models=models.clone();let tensors=tensors.clone();let streams=streams.clone();
            Box::pin(async move {
                let plan=omni_native_runtime::bindings::python::with_python(|py|
                    manager_close::Plan::capture(&owner,models.bind(py),tensors.bind(py),capacity_request,&streams))
                    .map_err(|e|e.to_string())?;
                owner.close_manager_owned(plan).await.map_err(|e|e.to_string())
            })
        }));
        pyo3::types::PyCapsule::new_with_destructor(py,service,Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    fn close_manager_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        models:&Bound<'_,pyo3::types::PyDict>,tensors:&Bound<'_,pyo3::types::PyDict>,capacity_request:u64,streams_json:&str)->PyResult<Py<PyAny>> {
        let plan=manager_close::Plan::capture(self,models,tensors,capacity_request,streams_json)?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.close_manager_owned(plan).await},|(),py|Ok(py.None()),error,||Ok(()))
    }
    fn close_manager(&self,py:Python<'_>,models:&Bound<'_,pyo3::types::PyDict>,tensors:&Bound<'_,pyo3::types::PyDict>,capacity_request:u64,streams_json:&str)->PyResult<()> {
        let plan=manager_close::Plan::capture(self,models,tensors,capacity_request,streams_json)?;
        py.without_gil(||omni_native_runtime::task::block_on(self.close_manager_owned(plan))).map_err(error)
    }
    fn pin_device_tmp_pool(&self,py:Python<'_>,device_name:&str)->PyResult<()> {
        let d=device(device_name).map_err(error)?;
        if d.is_none() {return Ok(());}
        let pool=self.pool_name(device_name,false).map_err(error)?;
        py.without_gil(||omni_native_runtime::task::block_on(self.mapping_async(&pool,d))).map(|_|()).map_err(error)
    }
    #[pyo3(signature=(streams_json="{}"))]
    fn close(&self,py:Python<'_>,streams_json:&str)->PyResult<()> {
        let streams:HashMap<u32,u64>=serde_json::from_str(streams_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        py.without_gil(||omni_native_runtime::task::block_on(self.close_owned(streams))).map_err(error)
    }
    #[pyo3(signature=(event_loop,port,streams_json="{}"))]
    fn close_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,streams_json:&str)->PyResult<Py<PyAny>> {
        let streams:HashMap<u32,u64>=serde_json::from_str(streams_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.close_owned(streams).await},|(),py|Ok(py.None()),error,||Ok(()))
    }
    /// Nonblocking submission for a synchronous compute owner's shutdown fence.
    /// Shares the same native close gate and physical IO drain as close_async.
    #[pyo3(signature=(streams_json="{}"))]
    fn submit_close(&self,py:Python<'_>,streams_json:&str)->PyResult<Py<PyAny>> {
        let streams:HashMap<u32,u64>=serde_json::from_str(streams_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let owner=self.clone();
        omni_native_runtime::bindings::future::owned_future_to_python(py,
            async move {owner.close_owned(streams).await},|(),py|Ok(py.None()),error)
    }

}

impl NativeResources {
    async fn query_output_owned(&self,request:u64,name:&str,key:&str,device_name:&str,spec:Option<TensorSpec>)->Result<(Option<ResourceTensor>,String)> {
        self.check()?;
        let pool=self.pool_name(device_name,false)?;
        let operation=self.client.next_operation_id(request)?;
        let physical_name=format!("{name}#{operation}");
        let query=json!({"name":physical_name,"key":key,"preferred_pools":[&pool]});
        let (kind,items)=if let Some(spec)=spec {("query_tensor_cache",json!([[query,spec]]))}else{("query_tensor_cache_any",json!([query]))};
        self.rpc_async("tmp",json!({"operation":kind,"owner":self.client.owner()?,"request":request,"operation_id":operation,"items":items})).await?;
        let receipt=self.wait_terminal_async(request,operation,false).await?;
        self.retire_tmp_async(request,&[operation]).await?;
        let hit=receipt["receipt"]["cache_hits"][0].clone();
        let tensor=if hit["hit"]==true {
            // Cache identity is independent of the consumer's storage pool.
            // Borrowing a hit pins its source allocation, but does not relocate
            // it. Reuse the standard native copy/fence path before mapping a
            // hit published by another device or registered pool.
            let mut promoted_from_colder = false;
            let resident_name=if hit["pool"].as_str()!=Some(pool.as_str()) {
                let layout=self.client.tensor_layouts_async(self.client.owner()?,request,
                    std::slice::from_ref(&physical_name)).await?.remove(0);
                if layout["allocation"]["location"]["pool"].as_str()!=Some(pool.as_str()) {
                    let copy=self.client.next_operation_id(request)?;
                    let destination=format!("{name}#{copy}");
                    self.rpc_async("tmp",json!({"operation":"copy_tensors","owner":self.client.owner()?,
                        "request":request,"operation_id":copy,"source":self.client.owner()?,
                        "source_request":request,"names":[[physical_name,destination]],
                        "expected":[layout["binding"]],"pool":pool})).await?;
                    self.wait_and_retire_tmp_async(request,copy).await?;
                    let _=self.rpc_async("tmp",json!({"operation":"release_names","owner":self.client.owner()?,
                        "request":request,"names":[&physical_name]})).await;
                    promoted_from_colder = true;
                    destination
                } else {physical_name}
            } else {physical_name};
            self.state.lock().aliases.insert((request,name.into()),resident_name.clone());
            if promoted_from_colder {
                let aux = hit.get("aux").cloned().unwrap_or(Value::Null);
                let _ = self.try_publish_tmp_cache_with_aux_best_effort(request, &resident_name, key, aux).await;
            }
            let handle=self.get_output_owned(request,&resident_name,device_name).await?;
            *handle.view.cache_key.lock()=Some(key.to_owned());
            Some(handle)
        }else{None};
        Ok((tensor,hit.to_string()))
    }
    async fn publish_output_owned(&self,request:u64,name:&str,key:&str,aux:Value)->Result<()> {
        self.check()?;
        let operation=self.client.next_operation_id(request)?;
        let physical=self.output_name(request,name);
        self.rpc_async("tmp",json!({"operation":"publish_tensor_cache","owner":self.client.owner()?,"request":request,"operation_id":operation,"items":[{"name":physical,"key":key,"aux":aux}]})).await?;
        self.wait_terminal_async(request,operation,false).await?;
        self.retire_tmp_async(request,&[operation]).await?;
        let cell={self.state.lock().tmp.get(&(request,physical)).cloned()};
        if let Some(cell)=cell {
            let entry=cell.lock_async().await;
            if let Some(entry)=entry.as_ref() {
                *entry.view.cache_key.lock()=Some(key.to_owned());
            }
        }
        Ok(())
    }
    async fn transfer_outputs_owned(&self,request:u64,targets:Value,moving:bool)->Result<String> {
        self.check()?;
        let operation=self.client.next_operation_id(request)?;
        self.rpc_async("tmp",json!({"operation":"transfer_tensors","owner":self.client.owner()?,
            "request":request,"operation_id":operation,"targets":targets,"moving":moving})).await?;
        let receipt=self.wait_terminal_async(request,operation,false).await?;
        // A transferred name is a request-owned output even when this client
        // never maps a tensor view for it. Enroll local destinations in the
        // existing alias cleanup index before another await: activation idle
        // cleanup must retire these bindings, not defer them until graph end.
        // RequestScope and physical reader grants remain the owners/fences.
        let owner=serde_json::to_value(self.client.owner()?)?;
        if let Some(targets)=targets.as_array() {
            let mut state=self.state.lock();
            for target in targets {
                if target["owner"]!=owner {continue;}
                if let (Some(request),Some(names))=(target["request"].as_u64(),target["names"].as_array()) {
                    for pair in names {
                        if let Some(name)=pair.get(1).and_then(Value::as_str) {
                            state.aliases.insert((request,name.into()),name.into());
                        }
                    }
                }
            }
        }
        self.retire_tmp_async(request,&[operation]).await?;
        Ok(receipt.to_string())
    }
    async fn handoff_request_owned(&self,request:u64,targets:Vec<u64>)->Result<()> {
        self.check()?;
        let cells={let state=self.state.lock();state.tmp.iter().filter(|((r,_),_)|*r==request)
            .map(|((_,name),cell)|(name.clone(),cell.clone())).collect::<Vec<_>>()};
        let mut names=Vec::new();
        for (name,cell) in cells {
            let entry=cell.lock_async().await;
            if let Some(entry)=entry.as_ref() {
                if !entry.access_state.is_reading() {return Err(DataFlowError::Busy("finish batch outputs before handoff".into()));}
                names.push((name.clone(),name));
            }
        }
        if names.is_empty() {return Ok(());}
        let owner=self.client.owner()?;
        let targets=targets.into_iter().collect::<std::collections::BTreeSet<_>>().into_iter()
            .map(|request|json!({"owner":owner,"request":request,"names":names})).collect::<Vec<_>>();
        self.transfer_outputs_owned(request,json!(targets),false).await?;
        Ok(())
    }
    async fn describe_outputs_owned(&self,request:u64,names:Vec<String>)->Result<String> {
        self.check()?;
        // A descriptor is metadata of a held resource, not evidence that its
        // request is live or permission to consume it. Borrow/copy/alias still
        // validate the original daemon RequestScope, including cancellation.
        // Resolve the alias and cell together; operation-qualified physical
        // names cannot accidentally reuse a previous logical name's layout.
        let selected={let state=self.state.lock();names.iter().map(|name| {
            let key=(request,name.clone());
            let name=if state.tmp.contains_key(&key) {name.clone()} else {
                state.aliases.get(&key).cloned().unwrap_or_else(||name.clone())
            };
            let cell=state.tmp.get(&(request,name.clone())).cloned();(name,cell)
        }).collect::<Vec<_>>()};
        let mut layouts=vec![Value::Null;selected.len()];let mut missing=Vec::new();
        for (index,(name,cell)) in selected.iter().enumerate() {
            if let Some(cell)=cell {
                // Same entry -> access -> layout order as producer completion
                // and cleanup. Hold no second entry/batch grant concurrently.
                let entry=cell.lock_async().await;
                self.check()?;
                if let Some(entry)=entry.as_ref().filter(|entry|entry.access_state.is_reading()) {
                    let access=entry.view.access.lock_async().await;
                    if access.is_some() {
                        if let Some(layout)=entry.view.read_layout.lock().as_ref() {
                            layouts[index]=layout.clone();continue;
                        }
                    }
                }
            }
            missing.push((index,name.clone()));
        }
        let names=missing.iter().map(|(_,name)|name.clone()).collect::<Vec<_>>();
        let remote=self.client.tensor_layouts_async(self.client.owner()?,request,&names).await?;
        for ((index,_),layout) in missing.into_iter().zip(remote) {layouts[index]=layout;}
        serde_json::to_string(&layouts).map_err(DataFlowError::from)
    }
    async fn describe_output_owned(&self,request:u64,name:&str)->Result<String> {
        self.check()?;
        let (name,cell)={let state=self.state.lock();let key=(request,name.into());
            let name=if state.tmp.contains_key(&key) {name.into()} else {
                state.aliases.get(&key).cloned().unwrap_or_else(||name.into())
            };
            let cell=state.tmp.get(&(request,name.clone())).cloned();(name,cell)
        };
        if let Some(cell)=cell {
            let entry=cell.lock_async().await;
            self.check()?;
            if let Some(entry)=entry.as_ref().filter(|entry|entry.access_state.is_reading()) {
                let access=entry.view.access.lock_async().await;
                if access.is_some() {
                    // As in the batch API, this grants no read access and may
                    // describe a still-held resource after remote cancellation.
                    if let Some(layout)=entry.view.read_layout.lock().as_ref() {return Ok(layout.to_string());}
                }
            }
        }
        self.rpc_async("tmp",json!({"operation":"read_tensor","owner":self.client.owner()?,
            "request":request,"name":name})).await.map(|value|value.to_string())
    }
    async fn prepare_external_outputs_owned(&self,request:u64,names:Vec<String>,specs:Vec<TensorSpec>,device_name:&str,participants:usize)->Result<String> {
        let bundle=self.prepare_external_outputs_serving_owned(request,names,specs,device_name,participants,None).await?;
        serde_json::to_string(&bundle).map_err(DataFlowError::from)
    }
    pub(crate) async fn prepare_external_outputs_serving_owned(&self,request:u64,names:Vec<String>,specs:Vec<TensorSpec>,device_name:&str,participants:usize,
        serving:Option<omni_flow_data_flow_v2::global_param::transfers::ServingBorrow>)->Result<ExternalOutputs> {
        self.check()?;
        self.prepare_external_outputs_captured_owned(request,names,specs,device_name,participants,serving).await
    }
    pub(super) async fn prepare_external_outputs_workspace_owned(&self,admission:&workspace::WorkspacePreparation,
        request:u64,names:Vec<String>,specs:Vec<TensorSpec>,device_name:&str,participants:usize,
        serving:Option<omni_flow_data_flow_v2::global_param::transfers::ServingBorrow>)->Result<ExternalOutputs> {
        admission.check(self,request)?;
        self.prepare_external_outputs_captured_owned(request,names,specs,device_name,participants,serving).await
    }
    /// Caller holds either its normal admission check or the exact original
    /// workspace preparation guard. No further check may reject that accepted
    /// workspace batch merely because global shutdown sealed new requests.
    async fn prepare_external_outputs_captured_owned(&self,request:u64,names:Vec<String>,specs:Vec<TensorSpec>,device_name:&str,participants:usize,
        serving:Option<omni_flow_data_flow_v2::global_param::transfers::ServingBorrow>)->Result<ExternalOutputs> {
            if participants==0 || participants>256 {return Err(invalid("native workspace participant count must be 1..256"));}
            if names.is_empty() || names.len()!=specs.len() {return Err(invalid("external temporary name/spec count"));}
            let owner=self.client.owner()?;let pool=self.pool_name(device_name,false)?;device(device_name)?;
            let operation=self.client.next_operation_id(request)?;
            if let Some(borrow)=serving {
                if borrow.serving_owner!=owner {return Err(invalid("workspace serving owner differs from submitting owner"));}
                self.client.admit_serving_operation_async(request,operation,borrow.serving_request,borrow.epoch).await?;
            }
            let logical_names=names;
            let names=logical_names.iter().map(|name|format!("{name}#{operation}")).collect::<Vec<_>>();
            // The original MM job is the only pending authority. No local
            // imported grant exists until the actual worker attaches it.
            let capability=json!({"owner":owner,"request":request,"operation":operation,
                                  "participant":{"rank":0,"component":0}});
            let bundle=ExternalOutputs {owner,request,operation,names,logical_names,specs,
                device:device_name.into(),capability,read_only:false};
            let submitted:Result<()>=async {
                let submitted=self.rpc_async("tmp",json!({"operation":"submit_tensor","owner":owner,"request":request,
                    "operation_id":operation,"pool":pool,"names":bundle.names,"specs":bundle.specs,"participants":participants})).await?;
                if submitted["producer_pending"]==true {
                    self.client.tensor_producer_layout_async(owner,request,operation).await?;
                }
                Ok(())
            }.await;
            if let Err(failure)=submitted {
                if let Some(borrow)=serving {
                    // The daemon alone can distinguish a rejected submission
                    // from accepted work whose response was lost. Tombstone
                    // only the former; the latter must join its real producer.
                    let cleanup=self.rollback_serving_external(bundle,borrow).await;
                    if let Err(cleanup)=cleanup {
                        return Err(DataFlowError::Transfer(format!("{failure}; serving workspace rollback unconfirmed: {cleanup}")));
                    }
                }
                return Err(failure);
            }
            Ok(bundle)
    }
    async fn prepare_external_readers_owned(&self,mut bundle:ExternalOutputs)->Result<String> {
            self.check()?;if bundle.owner!=self.client.owner()? || bundle.read_only {return Err(invalid("external reader source owner or access"));}
            self.wait_terminal_async(bundle.request,bundle.operation,false).await?;
            let operation=self.client.next_operation_id(bundle.request)?;let pool=self.pool_name(&bundle.device,false)?;
            self.rpc_async("tmp",json!({"operation":"borrow_tensors","owner":bundle.owner,"request":bundle.request,
                "operation_id":operation,"pool":pool,"names":bundle.names})).await?;
            bundle.operation=operation;bundle.read_only=true;
            bundle.capability=json!({"owner":bundle.owner,"request":bundle.request,"operation":operation,
                                    "participant":{"rank":0,"component":0}});
            serde_json::to_string(&bundle).map_err(DataFlowError::from)
    }
    async fn prepare_external_readers_batch_owned(&self,bundles:Vec<ExternalOutputs>)->Result<String> {
        self.prepare_external_readers_batch_serving_owned(bundles,None).await
    }
    async fn prepare_external_readers_batch_serving_owned(&self,bundles:Vec<ExternalOutputs>,serving:Option<omni_flow_data_flow_v2::global_param::transfers::ServingBorrow>)->Result<String> {
        self.check()?;
        let owner=self.client.owner()?;
        if bundles.iter().any(|bundle|bundle.owner!=owner || bundle.read_only) {
            return Err(invalid("external reader source owner or access"));
        }
        // Observe each source once before borrowing. Readiness is not cached
        // across calls; every consumer still gets a distinct canonical MM job.
        let mut sources=std::collections::BTreeSet::new();
        for bundle in &bundles {sources.insert((bundle.request,bundle.operation));}
        let limit=std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap();
        let ready=omni_native_runtime::task::collect_bounded(sources.into_iter().map(|(request,operation)|
            self.wait_terminal_async(request,operation,false)),limit).await;
        let failures=ready.into_iter().filter_map(|r|r.err().map(|e|e.to_string())).collect::<Vec<_>>();
        if !failures.is_empty() {return Err(DataFlowError::Transfer(format!("external reader batch: {}",failures.join("; "))));}
        self.borrow_ready_external_readers_owned(bundles,serving).await
    }
    async fn borrow_prepared_input_readers_owned(&self,request:u64,inputs:Vec<PreparedInputView>,device_name:String,consumers:usize,stream:Option<u64>,serving:Option<omni_flow_data_flow_v2::global_param::transfers::ServingBorrow>)->Result<Option<String>> {
        self.check()?;
        if inputs.is_empty() || inputs.len()>256 || consumers==0 || consumers>256 {return Err(invalid("prepared input batch bounds"));}
        let ordinal=device(&device_name)?;
        let mut names=Vec::new();let mut specs=Vec::new();
        // Validate the entire group before completing any source. A tensor
        // from another request/client/device follows ordinary copy transport.
        for input in &inputs {
            let Some(name)=&input.name else {return Ok(None)};
            if input.view.pid!=std::process::id() || input.view.device!=ordinal {return Ok(None);}
            let cell={self.state.lock().tmp.get(&(request,name.clone())).cloned()};
            let Some(cell)=cell else {return Ok(None)};
            if !cell.published.get().and_then(|(_,weak)|weak.upgrade()).is_some_and(|v|Arc::ptr_eq(&v,&input.view)) {return Ok(None);}
            let offset=usize::try_from(input.address.checked_sub(input.view.address).ok_or_else(||invalid("prepared input precedes allocation"))?).map_err(|_|invalid("prepared input offset"))?;
            let mut spec=input.spec.clone();spec.offset=offset;
            if spec.validate(input.view.bytes).is_err() || spec.offset<input.view.spec.offset || spec.span_end()?>input.view.spec.span_end()? {
                return Err(invalid("prepared input view exceeds original tensor"));
            }
            names.push(name.clone());specs.push(spec);
        }
        let mut snapshots=Vec::new();
        let mut checkpointed=std::collections::HashSet::new();
        let mut readers=None;
        let result:Result<()>=async {
            for (index,input) in inputs.iter().enumerate() {
                let name=names[index].clone();
                let cell={self.state.lock().tmp.get(&(request,name.clone())).cloned()}
                    .ok_or_else(||invalid("prepared input was released"))?;
                let cached=cell.lock_async().await;
                let entry=cached.as_ref().filter(|entry|Arc::ptr_eq(&entry.view,&input.view))
                    .ok_or_else(||invalid("prepared input identity changed"))?;
                if entry.access_state.is_reading() {continue;}
                if entry.access_state==EntryAccess::Retired {return Err(DataFlowError::Stale("prepared input producer already retired".into()));}
                let mut access=input.view.access.lock_async().await;
                if checkpointed.insert(Arc::as_ptr(&input.view.access) as usize) {
                    access.as_mut().ok_or_else(||invalid("prepared input producer closed"))?.checkpoint_async(stream).await?;
                }
                let operation=self.client.next_operation_id(request)?;
                let snapshot=tmp_publication::snapshot_name(&name,operation,None);
                self.rpc_async("tmp",json!({"operation":"publish_completed_tensor","owner":self.client.owner()?,
                    "request":request,"producer":entry.operation,"operation_id":operation,
                    "index":input.view.allocation_index,"name":snapshot,"spec":specs[index]})).await?;
                self.state.lock().aliases.insert((request,snapshot.clone()),snapshot.clone());
                snapshots.push(snapshot.clone());names[index]=snapshot;
            }
            // Completed range publication shares the original allocation and
            // producer fence; it does not create a redundant local read grant.
            let bundle=ExternalOutputs {owner:self.client.owner()?,request,operation:0,
                logical_names:names.clone(),names,specs,device:device_name,capability:Value::Null,read_only:false};
            readers=Some(self.borrow_ready_external_readers_owned(vec![bundle;consumers],serving).await?);
            Ok(())
        }.await;
        // Consumer jobs already pin their exact TensorLeases. Drop temporary
        // names now; scope cleanup remains the authority if this RPC fails.
        let cleanup=if snapshots.is_empty() {Ok(())} else {
            self.rpc_async("tmp",json!({"operation":"release_names","owner":self.client.owner()?,
                "request":request,"names":snapshots})).await.map(|_| {
                    let mut state=self.state.lock();
                    for name in &snapshots {state.aliases.remove(&(request,name.clone()));}
                })
        };
        drop(inputs);
        if result.is_err() || cleanup.is_err() {
            let mut errors=result.err().into_iter().chain(cleanup.err()).map(|e|e.to_string()).collect::<Vec<_>>();
            if let Some(readers)=readers {
                errors.extend(self.release_external_outputs_batch_owned(serde_json::from_str(&readers)?).await.into_iter().map(|e|e.to_string()));
            }
            return Err(DataFlowError::Transfer(format!("prepared input readers: {}",errors.join("; "))));
        }
        Ok(readers)
    }
    async fn borrow_ready_external_readers_owned(&self,bundles:Vec<ExternalOutputs>,serving:Option<omni_flow_data_flow_v2::global_param::transfers::ServingBorrow>)->Result<String> {
        let owner=self.client.owner()?;
        let limit=std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap();
        let mut failures=Vec::new();
        let mut groups=std::collections::BTreeMap::new();
        for (index,bundle) in bundles.into_iter().enumerate() {
            groups.entry((bundle.request,bundle.device.clone())).or_insert_with(Vec::new).push((index,bundle));
        }
        let mut batches=Vec::new();
        for ((request,device),items) in groups {
            let pool=self.pool_name(&device,false)?;
            for chunk in items.chunks(256) {batches.push((request,pool.clone(),chunk.to_vec()));}
        }
        let results=omni_native_runtime::task::collect_bounded(batches.into_iter().map(|(request,pool,mut items)|async move {
            let mut operations=Vec::with_capacity(items.len());
            for (_,bundle) in &mut items {
                let operation=self.client.next_operation_id(request)?;
                operations.push((operation,bundle.names.clone()));
                bundle.operation=operation;bundle.read_only=true;
                bundle.capability=json!({"owner":owner,"request":request,"operation":operation,
                    "participant":{"rank":0,"component":0}});
            }
            let mut admitted=0;
            let result:Result<()>=async {
                if let Some(borrow)=serving {
                    if borrow.serving_owner!=owner {return Err(invalid("reader serving owner differs from submitting owner"));}
                    for (_,bundle) in &items {
                        self.client.admit_serving_operation_async(request,bundle.operation,borrow.serving_request,borrow.epoch).await?;
                        admitted+=1;
                    }
                }
                self.rpc_async("tmp",json!({"operation":"borrow_tensors_batch","owner":owner,"request":request,
                    "pool":pool,"items":operations})).await?;
                Ok(())
            }.await;
            if let Err(failure)=result {
                if let Some(borrow)=serving {
                    let mut errors=Vec::new();
                    for (_,bundle) in items.into_iter().take(admitted) {
                        if let Err(error)=self.rollback_serving_external(bundle,borrow).await {errors.push(error.to_string());}
                    }
                    if !errors.is_empty() {return Err(DataFlowError::Transfer(format!("{failure}; serving readers rollback unconfirmed: {}",errors.join("; "))));}
                }
                return Err(failure);
            }
            Ok::<_,DataFlowError>(items)
        }),limit).await;
        let mut readers=Vec::new();
        for result in results {match result {
            Ok(items)=>readers.extend(items),Err(error)=>failures.push(error.to_string()),
        }}
        if !failures.is_empty() {
            // All in-flight batches have joined. Drain successful siblings;
            // failed atomic batches never expose any reader capabilities.
            failures.extend(self.release_external_outputs_batch_owned(readers.into_iter().map(|(_,r)|r).collect()).await.into_iter().map(|e|e.to_string()));
            return Err(DataFlowError::Transfer(format!("external reader batch: {}",failures.join("; "))));
        }
        readers.sort_by_key(|(index,_)|*index);
        serde_json::to_string(&readers.into_iter().map(|(_,reader)|reader).collect::<Vec<_>>()).map_err(DataFlowError::from)
    }
    pub(crate) async fn await_external_outputs_owned(&self,bundle:ExternalOutputs)->Result<String> {
            self.check()?;
            if bundle.owner!=self.client.owner()? || bundle.names.is_empty() || bundle.names.len()!=bundle.specs.len() {
                return Err(invalid("external temporary bundle identity"));
            }
            self.wait_terminal_async(bundle.request,bundle.operation,false).await?;
            let mut sources=Vec::with_capacity(bundle.names.len());
            let layouts=self.client.tensor_layouts_async(bundle.owner,bundle.request,&bundle.names).await?;
            for ((name,spec),layout) in bundle.names.iter().zip(&bundle.specs).zip(layouts) {
                if layout["spec"]!=serde_json::to_value(spec)? {return Err(invalid("external temporary specification changed"));}
                sources.push(json!({"owner":bundle.owner,"request":bundle.request,"name":name,
                    "binding":layout["binding"],"allocation":layout["allocation"],"spec":layout["spec"],
                    "view":spec,"endpoint":self.endpoint,"remote_address":self.remote_address}));
            }
            serde_json::to_string(&sources).map_err(DataFlowError::from)
    }
    async fn release_external_outputs_batch_owned(&self,bundles:Vec<ExternalOutputs>)->Vec<DataFlowError> {
        // Original per-operation ownership and idempotent ACKs are unchanged.
        // Drain every sibling, even after another exact operation fails.
        omni_native_runtime::task::collect_bounded(
            bundles.into_iter().map(|bundle|self.release_external_outputs_owned(bundle)),
            std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap())
            .await.into_iter().filter_map(std::result::Result::err).collect()
    }
    pub(crate) async fn release_external_outputs_owned(&self,bundle:ExternalOutputs)->Result<()> {
            // Retirement closes new admission, but existing producers/readers
            // must still be able to return their real physical completion.
            self.client.owner()?;
            if bundle.owner!=self.client.owner()? {return Err(invalid("external temporary bundle owner"));}
            match self.retire_tmp_async(bundle.request,&[bundle.operation]).await {
                Ok(())=>{}, // Includes a repeated ACK of this exact operation.
                Err(DataFlowError::Busy(_))=> {
                    let deadline=Instant::now()+Duration::from_secs(30);
                    let mut delay=Duration::from_micros(250);
                    loop {match self.rpc_async("tmp",json!({"operation":"cancel_producers","owner":bundle.owner,
                        "request":bundle.request,"operations":[bundle.operation]})).await {
                        Err(error @ DataFlowError::Busy(_))=> {
                            if Instant::now()>=deadline {return Err(error);}
                            omni_native_runtime::io::sleep(delay).await?;
                            delay=(delay*2).min(Duration::from_millis(10));
                        },
                        result=>{result?;break;}
                    }}
                    self.wait_terminal_async(bundle.request,bundle.operation,true).await?;
                    self.retire_tmp_async(bundle.request,&[bundle.operation]).await?;
                },
                Err(error)=>return Err(error),
            }
            if !bundle.read_only {self.rpc_async("tmp",json!({"operation":"release_names","owner":bundle.owner,
                "request":bundle.request,"names":bundle.names})).await?;}
            Ok(())
    }
    async fn retire_tmp_async(&self,request:u64,operations:&[u64])->Result<()> {
        for batch in operations.chunks(256) {
            self.rpc_async("tmp",json!({"operation":"retire_operations","owner":self.client.owner()?,
                "request":request,"operations":batch})).await?;
        }
        Ok(())
    }
}

pub(super) fn view_cache_key(base_key:&str,backing:&TensorSpec,view:&TensorSpec)->String {
    if view==backing {
        return base_key.to_owned();
    }
    let dims=view.shape.iter().map(ToString::to_string).collect::<Vec<_>>().join("x");
    format!("{base_key}:v:{}:{dims}:{:?}",view.offset,view.dtype)
}

pub(super) fn source_cache_key<'a>(explicit:Option<&'a str>,source:&'a Value)->Option<&'a str> {
    explicit
        .filter(|value|!value.trim().is_empty())
        .or_else(||source.get("cache_key").and_then(Value::as_str).filter(|value|!value.trim().is_empty()))
}

fn tmp_remote_selector(source:&Value)->Value {
    tmp_remote_selector_sliced(source,None)
}

fn tmp_remote_selector_sliced(source:&Value,slice:Option<&TensorSpec>)->Value {
    let mut selector=json!({
        "resource":"tmp",
        "owner":source["owner"],
        "request":source["request"],
        "name":source["name"],
        "binding":source["binding"],
        "spec":source["spec"],
        "allocation":source["allocation"]
    });
    if source.get("compact").and_then(Value::as_bool).unwrap_or(false) {
        selector["compact"]=Value::Bool(true);
    }
    if let Some(sub_spec)=slice {
        if let Ok(encoded)=serde_json::to_value(sub_spec) {
            selector["slice"]=encoded;
        }
    }
    selector
}

impl NativeResources {
    pub(crate) fn device_for_tmp_pool(&self,pool:&str,allowed_devices:&[String])->Option<String> {
        if pool.is_empty() {return None;}
        allowed_devices.iter().find(|dev| {
            self.pools.get(dev.as_str()).is_some_and(|entry|entry.tmp==pool)
        }).cloned()
    }

    /// Priority-0 check: if `source` already lives on this local MM (same
    /// endpoint & epoch) AND its pool belongs to one of `allowed_devices`
    /// (scoped to this role's cards), return that resident device immediately
    /// for zero-copy reuse without scanning all cards or querying PoolUsage.
    pub(crate) fn local_role_reuse_device(&self,source:&Value,allowed_devices:&[String])->Option<String> {
        let same_local_mm=source["endpoint"].as_str()==Some(self.endpoint.as_str())
            && self.client.owner().ok().is_some_and(|owner|source["owner"]["epoch"].as_u64()==Some(owner.epoch));
        if !same_local_mm {
            return None;
        }
        let src_pool=source["allocation"]["location"]["pool"].as_str();
        let role_target_pools:Vec<(String,String)>=allowed_devices.iter().filter_map(|dev| {
            self.pools.get(dev.as_str())
                .filter(|entry|!entry.tmp.is_empty())
                .map(|entry|(dev.clone(),entry.tmp.clone()))
        }).collect();
        omni_flow_data_flow_v2::sdk::sharded_tmp::resolve_local_role_reuse_device(
            same_local_mm,
            src_pool,
            &role_target_pools,
        )
    }

    pub(crate) async fn query_accelerator_tmp_headroom(&self,targets:&[String])->Vec<omni_flow_data_flow_v2::sdk::sharded_tmp::DevicePoolHeadroom> {
        use omni_flow_data_flow_v2::sdk::sharded_tmp::DevicePoolHeadroom;
        let mut pool_by_device=Vec::with_capacity(targets.len());
        let mut pool_names=Vec::with_capacity(targets.len());
        for dev in targets {
            if let Ok(pool)=self.pool_name(dev,false) {
                pool_by_device.push((dev.clone(),pool.clone()));
                pool_names.push(pool);
            }
        }
        if pool_names.is_empty() {
            return Vec::new();
        }
        let fallback=||pool_by_device.iter().map(|(dev,_)|DevicePoolHeadroom {
            device:dev.clone(),free_bytes:0,capacity_bytes:0
        }).collect::<Vec<_>>();
        let Ok(reply)=self.rpc_async("tmp",json!({"operation":"pool_usage","pools":pool_names})).await else {
            return fallback();
        };
        let Some(entries)=reply.get("pools").and_then(Value::as_array) else {
            return fallback();
        };
        let mut by_pool=HashMap::with_capacity(entries.len());
        for entry in entries {
            if let Some(pool)=entry.get("pool").and_then(Value::as_str) {
                let free=entry.get("free_bytes").and_then(Value::as_u64).unwrap_or(0) as usize;
                let cap=entry.get("capacity_bytes").and_then(Value::as_u64).unwrap_or(0) as usize;
                by_pool.insert(pool.to_owned(),(free,cap));
            }
        }
        pool_by_device.into_iter().map(|(dev,pool)| {
            let (free_bytes,capacity_bytes)=by_pool.get(&pool).copied().unwrap_or((0,0));
            DevicePoolHeadroom {device:dev,free_bytes,capacity_bytes}
        }).collect()
    }

    pub(crate) async fn try_borrow_cached_tmp_name(
        &self,
        request:u64,
        name:&str,
        cache_key:&str,
        spec:Option<&TensorSpec>,
        allowed_devices:&[String],
    )->Result<Option<(String,TensorSpec)>> {
        self.check()?;
        let preferred_pools: Vec<String> = allowed_devices
            .iter()
            .filter_map(|dev| self.pools.get(dev.as_str()).map(|e| e.tmp.clone()))
            .filter(|pool| !pool.is_empty())
            .collect();
        let operation=self.client.next_operation_id(request)?;
        let query=json!({"name":name,"key":cache_key,"preferred_pools":preferred_pools});
        let (kind,items)=if let Some(spec)=spec {
            ("query_tensor_cache",json!([[query,spec]]))
        } else {
            ("query_tensor_cache_any",json!([query]))
        };
        let submitted=self.rpc_async("tmp",json!({
            "operation":kind,
            "owner":self.client.owner()?,
            "request":request,
            "operation_id":operation,
            "items":items
        })).await;
        if matches!(submitted,Err(DataFlowError::Invalid(_)|DataFlowError::Stale(_))) {
            return Ok(None);
        }
        submitted?;
        let terminal=self.wait_terminal_async(request,operation,false).await;
        let _=self.retire_tmp_async(request,&[operation]).await;
        let receipt=match terminal {
            Ok(receipt)=>receipt,
            Err(DataFlowError::Invalid(_)|DataFlowError::Stale(_))=>return Ok(None),
            Err(error)=>return Err(error),
        };
        let hit=&receipt["receipt"]["cache_hits"][0];
        if hit["hit"]!=true {
            return Ok(None);
        }
        let hit_pool=hit["pool"].as_str().unwrap_or("");
        if let Some(matched_device)=self.device_for_tmp_pool(hit_pool,allowed_devices) {
            self.state.lock().aliases.insert((request,name.to_owned()),name.to_owned());
            let resident_spec=if let Some(expected)=spec {
                expected.clone()
            } else {
                let layouts=self.client.tensor_layouts_async(self.client.owner()?,request,&[name.to_owned()]).await?;
                serde_json::from_value::<TensorSpec>(
                    layouts.first().ok_or_else(||invalid("cached tensor layout missing"))?["spec"].clone()
                )?
            };
            return Ok(Some((matched_device,resident_spec)));
        }
        // Cross-tier local promotion: hit resides on a colder local tmp tier
        // (e.g. `cpu-tmp` or `ssd-tmp` or sibling local pool). Promote locally
        // into an allowed target device pool via `copy_tensors` instead of
        // falling back to cross-node RDMA.
        if allowed_devices.is_empty() {
            let _=self.rpc_async("tmp",json!({
                "operation":"release_names",
                "owner":self.client.owner()?,
                "request":request,
                "names":[name]
            })).await;
            return Ok(None);
        }
        let multi_accel = allowed_devices.len() > 1
            && (allowed_devices.iter().all(|d| d.starts_with("cuda:"))
                || allowed_devices.iter().all(|d| d.starts_with("npu:")));
        let target_device = if multi_accel {
            let headroom = self.query_accelerator_tmp_headroom(allowed_devices).await;
            omni_flow_data_flow_v2::sdk::sharded_tmp::choose_least_used_device(&headroom)
                .unwrap_or_else(|| allowed_devices[0].clone())
        } else {
            allowed_devices[0].clone()
        };
        let Ok(target_pool) = self.pool_name(&target_device, false) else {
            let _=self.rpc_async("tmp",json!({
                "operation":"release_names",
                "owner":self.client.owner()?,
                "request":request,
                "names":[name]
            })).await;
            return Ok(None);
        };
        let layouts = match self.client.tensor_layouts_async(self.client.owner()?, request, &[name.to_owned()]).await {
            Ok(layouts) if !layouts.is_empty() => layouts,
            Ok(_) | Err(_) => {
                let _=self.rpc_async("tmp",json!({
                    "operation":"release_names",
                    "owner":self.client.owner()?,
                    "request":request,
                    "names":[name]
                })).await;
                return Ok(None);
            }
        };
        let layout = &layouts[0];
        let resident_spec = match serde_json::from_value::<TensorSpec>(layout["spec"].clone()) {
            Ok(parsed) => parsed,
            Err(_) => {
                let _=self.rpc_async("tmp",json!({
                    "operation":"release_names",
                    "owner":self.client.owner()?,
                    "request":request,
                    "names":[name]
                })).await;
                return Ok(None);
            }
        };
        if spec.is_some_and(|expected| expected != &resident_spec) {
            let _=self.rpc_async("tmp",json!({
                "operation":"release_names",
                "owner":self.client.owner()?,
                "request":request,
                "names":[name]
            })).await;
            return Ok(None);
        }
        let copy = self.client.next_operation_id(request)?;
        let promoted_name = format!("{name}#promote-{copy}");
        let copy_res = self.rpc_async("tmp", json!({
            "operation": "copy_tensors",
            "owner": self.client.owner()?,
            "request": request,
            "operation_id": copy,
            "source": self.client.owner()?,
            "source_request": request,
            "names": [[name, &promoted_name]],
            "expected": [layout["binding"]],
            "pool": target_pool,
        })).await;
        let promoted_ok = match copy_res {
            Ok(_) => match self.wait_and_retire_tmp_async(request, copy).await {
                Ok(_) => true,
                Err(DataFlowError::Cancelled) => {
                    let _=self.rpc_async("tmp",json!({
                        "operation":"release_names",
                        "owner":self.client.owner()?,
                        "request":request,
                        "names":[name]
                    })).await;
                    return Err(DataFlowError::Cancelled);
                }
                Err(_) => false,
            },
            Err(DataFlowError::Cancelled) => {
                let _=self.rpc_async("tmp",json!({
                    "operation":"release_names",
                    "owner":self.client.owner()?,
                    "request":request,
                    "names":[name]
                })).await;
                return Err(DataFlowError::Cancelled);
            }
            Err(_) => false,
        };
        let _=self.rpc_async("tmp",json!({
            "operation":"release_names",
            "owner":self.client.owner()?,
            "request":request,
            "names":[name]
        })).await;
        if !promoted_ok {
            return Ok(None);
        }
        self.state.lock().aliases.insert((request, name.to_owned()), promoted_name.clone());
        let aux = hit.get("aux").cloned().unwrap_or(Value::Null);
        let _ = self.try_publish_tmp_cache_with_aux_best_effort(request, &promoted_name, cache_key, aux).await;
        Ok(Some((target_device, resident_spec)))
    }

    pub(crate) async fn try_publish_tmp_cache_best_effort(&self,request:u64,name:&str,cache_key:&str)->Result<bool> {
        self.try_publish_tmp_cache_with_aux_best_effort(request, name, cache_key, Value::Null).await
    }

    async fn try_publish_tmp_cache_with_aux_best_effort(&self,request:u64,name:&str,cache_key:&str,aux:Value)->Result<bool> {
        self.check()?;
        let operation=self.client.next_operation_id(request)?;
        let physical=self.output_name(request,name);
        let submitted=self.rpc_async("tmp",json!({
            "operation":"publish_tensor_cache",
            "owner":self.client.owner()?,
            "request":request,
            "operation_id":operation,
            "items":[{"name":physical,"key":cache_key,"aux":aux}]
        })).await;
        if matches!(submitted,Err(DataFlowError::Invalid(_)|DataFlowError::Stale(_))) {
            return Ok(false);
        }
        submitted?;
        let terminal=self.wait_terminal_async(request,operation,false).await;
        let _=self.retire_tmp_async(request,&[operation]).await;
        match terminal {
            Ok(_)=>Ok(true),
            Err(DataFlowError::Invalid(_)|DataFlowError::Stale(_))=>Ok(false),
            Err(error)=>Err(error),
        }
    }

    /// Materialize one whole or row-sliced source tensor into `device_name`,
    /// dispatching either remote multi-segment RDMA (`slice` on selector) or
    /// local sliced `copy_tensors` / zero-copy `alias_tensors`.
    pub(crate) async fn materialize_sliced_output_owned(
        &self,
        request:u64,
        source:Value,
        name:String,
        slice_spec:Option<&TensorSpec>,
        device_name:&str,
    )->Result<(Value,TensorSpec)> {
        self.check()?;
        let operation=self.client.next_operation_id(request)?;
        let pool=self.pool_name(device_name,false)?;
        let local=source["endpoint"].as_str()==Some(&self.endpoint)
            && source["owner"]["epoch"].as_u64()==Some(self.client.owner()?.epoch);
        let submitted=if local {
            let same_pool=source["allocation"]["location"]["pool"].as_str()==Some(pool.as_str());
            if same_pool && slice_spec.is_none() {
                self.rpc_async("tmp",json!({
                    "operation":"alias_tensors",
                    "owner":self.client.owner()?,
                    "request":request,
                    "operation_id":operation,
                    "source":source["owner"],
                    "source_request":source["request"],
                    "names":[[source["name"],name]],
                    "expected":[source["binding"]],
                    "pool":pool,
                    "auto_retire":true
                })).await?
            } else {
                let mut body=json!({
                    "operation":"copy_tensors",
                    "owner":self.client.owner()?,
                    "request":request,
                    "operation_id":operation,
                    "source":source["owner"],
                    "source_request":source["request"],
                    "names":[[source["name"],name]],
                    "expected":[source["binding"]],
                    "pool":pool
                });
                if let Some(sub_spec)=slice_spec {
                    body["slices"]=json!([sub_spec]);
                }
                self.rpc_async("tmp",body).await?
            }
        } else {
            let address=source["remote_address"].as_str()
                .ok_or_else(||invalid("source MM has no configured trusted remote endpoint"))?;
            let selector=tmp_remote_selector_sliced(&source,slice_spec);
            self.rpc_async("tmp",json!({
                "operation":"remote_copy_tensors",
                "owner":self.client.owner()?,
                "request":request,
                "operation_id":operation,
                "address":address,
                "selectors":[selector],
                "names":[name],
                "pool":pool
            })).await?
        };
        let ready_status=Self::terminal_status_from_reply(&submitted,operation,false)?;
        let already_retired=submitted.get("retired").and_then(Value::as_bool).unwrap_or(false);
        let receipt=if let Some(status)=ready_status {
            if !already_retired {
                self.retire_materialized_tmp_async(request,operation).await?;
            }
            status
        } else {
            self.wait_and_retire_tmp_async(request,operation).await?
        };
        self.state.lock().aliases.insert((request,name.clone()),name.clone());
        let dst_spec=if let Some(sub)=slice_spec {
            let fallback=TensorSpec::contiguous(sub.dtype,sub.shape.clone());
            receipt
                .get("receipt")
                .and_then(|r|r.get("views"))
                .and_then(Value::as_array)
                .and_then(|views|views.first())
                .and_then(|entry|entry.get("spec"))
                .and_then(|spec|serde_json::from_value::<TensorSpec>(spec.clone()).ok())
                .unwrap_or(fallback)
        } else {
            let mut views=vec![serde_json::from_value::<TensorSpec>(source["view"].clone())?];
            rebase_materialized_views(std::slice::from_ref(&source),&mut views,&receipt)?;
            views.pop().unwrap()
        };
        Ok((receipt,dst_spec))
    }
}

fn rebase_materialized_views(sources:&[Value],views:&mut [TensorSpec],receipt:&Value)->Result<()> {
    let Some(dst_views)=receipt.get("receipt").and_then(|r|r.get("views")).and_then(Value::as_array) else {return Ok(());};
    if dst_views.is_empty() {return Ok(());}
    let mut unique:HashMap<String,usize>=HashMap::new();
    let mut unique_index=0usize;
    for (source,view) in sources.iter().zip(views.iter_mut()) {
        let selector=tmp_remote_selector(source);
        let identity=serde_json::to_string(&selector)?;
        let idx=*unique.entry(identity).or_insert_with(|| {let i=unique_index;unique_index+=1;i});
        let Some(dst_entry)=dst_views.get(idx) else {continue;};
        let dst_spec:TensorSpec=serde_json::from_value(dst_entry["spec"].clone())?;
        let src_spec:TensorSpec=serde_json::from_value(source["spec"].clone())?;
        if dst_spec!=src_spec {
            if *view==src_spec {
                *view=dst_spec;
            } else if dst_spec.offset==0 && dst_spec.strides.is_empty() && src_spec.is_contiguous()? && view.offset>=src_spec.offset {
                view.offset-=src_spec.offset;
            }
        }
    }
    Ok(())
}

impl NativeResources {
    // Copy and descriptor publication share one owned Future. Keep the
    // existing physical completion and read grants across the continuation;
    // no Python resumption is needed between these two resource operations.
    async fn materialize_input_sources_owned(&self,request:u64,sources:Vec<Value>,names:Vec<String>,device_name:&str)->Result<Vec<Value>> {
        if names.is_empty() || names.len()!=sources.len() || names.len()>256 {
            return Err(invalid("input name/source count"));
        }
        let mut unique=std::collections::HashSet::new();
        if names.iter().any(|name|!unique.insert(name)) {
            return Err(invalid("duplicate input name"));
        }
        // Validate view metadata before submitting any physical work.
        let mut views=sources.iter().map(|source|serde_json::from_value::<TensorSpec>(source["view"].clone()))
            .collect::<std::result::Result<Vec<_>,_>>()?;
        let (receipt,operation,already_retired)=self.materialize_outputs_until_terminal(request,sources.clone(),names.clone(),device_name,true).await?;
        rebase_materialized_views(&sources,&mut views,&receipt)?;
        // Copy/alias already published these request-owned names, even if
        // borrowing below fails before an Entry can be installed. Register
        // them in the existing cleanup ledger rather than rely on owner close.
        {let mut state=self.state.lock();for name in &names {
            state.aliases.insert((request,name.clone()),name.clone());
        }}
        if already_retired {
            let diagnostic=omni_flow_data_flow_v2::sdk::history_diagnostics::Timer::wall(request,operation,"materialize.export_descriptor");
            let result=self.export_known_output_sources_owned(request,names,views,device_name).await;
            diagnostic.finish(result.is_ok());
            return result;
        }
        // Terminal copy/alias publication is the data dependency. Retiring its
        // receipt does not invalidate the independently published names or the
        // new reader grant. Join both operations without short-circuiting: an
        // error must not abandon an accepted reader or hide a retire failure.
        // Exported readers stay in the original request's Entry ledger, including
        // on failure; its existing managed/unmanaged cleanup owns their fence.
        let results=omni_native_runtime::task::collect_bounded([Some((names,views)),None].into_iter().map(|export| {
            async move {
                if let Some((names,views))=export {
                    let diagnostic=omni_flow_data_flow_v2::sdk::history_diagnostics::Timer::wall(request,operation,"materialize.export_descriptor");
                    let result=self.export_known_output_sources_owned(request,names,views,device_name).await;
                    diagnostic.finish(result.is_ok());result
                } else {
                    self.retire_materialized_tmp_async(request,operation).await.map(|()|Vec::new())
                }
            }
        }),std::num::NonZeroUsize::new(2).unwrap()).await;
        let mut output=Vec::new();let mut failures=Vec::new();
        for result in results {match result {Ok(values)=>output.extend(values),Err(error)=>failures.push(error)}}
        match failures.len() {
            0=>Ok(output),1=>Err(failures.pop().unwrap()),
            _=>Err(DataFlowError::Transfer(format!("input materialization: {}",failures.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")))),
        }
    }
    async fn materialize_outputs_owned(&self,request:u64,sources:Vec<Value>,names:Vec<String>,device_name:&str)->Result<String> {
        self.materialize_outputs_with_operation(request,sources,names,device_name).await.map(|(receipt,_)|receipt.to_string())
    }
    async fn materialize_outputs_with_operation(&self,request:u64,sources:Vec<Value>,names:Vec<String>,device_name:&str)->Result<(Value,u64)> {
        let (receipt,operation,already_retired)=self.materialize_outputs_until_terminal(request,sources,names,device_name,true).await?;
        if !already_retired {
            self.retire_materialized_tmp_async(request,operation).await?;
        }
        Ok((receipt,operation))
    }
    // Caller must retire the returned terminal receipt before completing its
    // owned Future. Intermediate duplicate-name operations are retired here.
    async fn materialize_outputs_until_terminal(&self,request:u64,sources:Vec<Value>,names:Vec<String>,device_name:&str,auto_retire:bool)->Result<(Value,u64,bool)> {
            self.check()?;if sources.is_empty() || sources.len()!=names.len() {return Err(invalid("tensor materialization batch"));}
            let operation=self.client.next_operation_id(request)?;let pool=self.pool_name(device_name,false)?;
            let first=&sources[0];
            if sources.iter().any(|s|s["endpoint"]!=first["endpoint"] || s["owner"]!=first["owner"] || s["request"]!=first["request"]) {return Err(invalid("one source request per tensor materialization batch"));}
            let local=first["endpoint"].as_str()==Some(&self.endpoint) && first["owner"]["epoch"].as_u64()==Some(self.client.owner()?.epoch);
            // Multiple logical views can refer to one immutable source backing.
            // Copy that capability once on both local and remote paths, then
            // bind additional names to the completed destination. View layouts
            // are validated/exported separately by materialize_input_sources_owned.
            let mut unique:HashMap<String,String>=HashMap::new();let mut selectors=Vec::new();
            let mut copied_names=Vec::new();let mut aliases=Vec::new();let mut pairs=Vec::new();let mut expected=Vec::new();
            for (source,name) in sources.iter().zip(&names) {
                let selector=tmp_remote_selector(source);
                let identity=serde_json::to_string(&selector)?;
                if let Some(original)=unique.get(&identity) {aliases.push((original.clone(),name.clone()));}
                else {
                    unique.insert(identity,name.clone());selectors.push(selector);copied_names.push(name.clone());
                    pairs.push(json!([source["name"],name]));expected.push(source["binding"].clone());
                }
            }
            let diagnostic=omni_flow_data_flow_v2::sdk::history_diagnostics::Timer::wall(request,operation,"materialize.submit");
            let submitted=if local {
                let same_pool=sources.iter().all(|source|source["allocation"]["location"]["pool"].as_str()==Some(pool.as_str()));
                if same_pool {
                    self.rpc_async("tmp",json!({"operation":"alias_tensors","owner":self.client.owner()?,"request":request,"operation_id":operation,"source":first["owner"],"source_request":first["request"],"names":pairs,"expected":expected,"pool":pool,"auto_retire":auto_retire})).await
                } else {
                    self.rpc_async("tmp",json!({"operation":"copy_tensors","owner":self.client.owner()?,"request":request,"operation_id":operation,"source":first["owner"],"source_request":first["request"],"names":pairs,"expected":expected,"pool":pool})).await
                }
            } else {
                let address=first["remote_address"].as_str().ok_or_else(||invalid("source MM has no configured trusted remote endpoint"))?;
                self.rpc_async("tmp",json!({"operation":"remote_copy_tensors","owner":self.client.owner()?,"request":request,"operation_id":operation,"address":address,"selectors":selectors,"names":copied_names,"pool":pool})).await
            };
            diagnostic.finish(submitted.is_ok());
            let submitted=submitted?;
            let ready_status=Self::terminal_status_from_reply(&submitted,operation,false)?;
            let already_retired=submitted.get("retired").and_then(Value::as_bool).unwrap_or(false);
            if !aliases.is_empty() {
                let copy_status=if already_retired {
                    ready_status.unwrap_or(Value::Null)
                } else if let Some(status)=ready_status {
                    self.retire_materialized_tmp_async(request,operation).await?;
                    status
                } else {
                    self.wait_and_retire_tmp_async(request,operation).await?
                };
                let alias_operation=self.client.next_operation_id(request)?;let owner=self.client.owner()?;
                let diagnostic=omni_flow_data_flow_v2::sdk::history_diagnostics::Timer::wall(request,alias_operation,"materialize.submit");
                let submitted=self.rpc_async("tmp",json!({"operation":"transfer_tensors","owner":owner,"request":request,"operation_id":alias_operation,"moving":false,
                    "targets":[{"owner":owner,"request":request,"names":aliases}]})).await;
                diagnostic.finish(submitted.is_ok());submitted?;
                let mut alias_status=self.wait_materialized_tmp_async(request,alias_operation).await?;
                if let (Some(dst),Some(src_views))=(alias_status.get_mut("receipt").and_then(Value::as_object_mut),copy_status.get("receipt").and_then(|r|r.get("views")).cloned()) {
                    dst.insert("views".into(),src_views);
                }
                return Ok((alias_status,alias_operation,false));
            }
            if let Some(status)=ready_status {
                return Ok((status,operation,already_retired));
            }
            self.wait_materialized_tmp_async(request,operation).await.map(|v|(v,operation,false))
    }
    async fn get_output_owned(&self,request:u64,name:&str,device_name:&str)->Result<ResourceTensor> {
        Ok(self.get_outputs_owned(request,vec![name.into()],device_name).await?.remove(0))
    }
    async fn get_outputs_owned(&self,request:u64,names:Vec<String>,device_name:&str)->Result<Vec<ResourceTensor>> {
        self.check()?;let d=device(device_name)?;let pool=self.pool_name(device_name,false)?;
        let names=names.iter().map(|name|self.output_name(request,name)).collect::<Vec<_>>();
        // Canonical lock order across overlapping input lists, with duplicates
        // resolved once and reconstructed in the original input order.
        let unique=names.iter().cloned().collect::<std::collections::BTreeSet<_>>().into_iter().collect::<Vec<_>>();
        let mut ready=HashMap::new();
        for names in unique.chunks(64) {
            let cells=self.tmp_entries(request,names)?;let mut entries=Vec::with_capacity(cells.len());
            for cell in &cells {entries.push(cell.lock_async().await);}
            self.check()?;
            let mut missing=Vec::new();
            for (index,entry) in entries.iter().enumerate() {
                if let Some(entry)=entry.as_ref() {
                    if entry.access_state==EntryAccess::Writing {return Err(DataFlowError::Busy("temporary output is still being written".into()));}
                    if entry.view.device!=d || entry.pool!=pool {return Err(invalid("temporary input device/pool mismatch"));}
                    if entry.access_state==EntryAccess::Retired {return Err(DataFlowError::Stale("producer retired; read its published snapshot binding".into()));}
                    ready.insert(names[index].clone(),entry.view.clone());
                } else {missing.push(index);}
            }
            if missing.is_empty() {continue;}
            let wanted=missing.iter().map(|i|names[*i].clone()).collect::<Vec<_>>();
            let operation=self.client.next_operation_id(request)?;
            // The original reader admission already captures these exact
            // bindings/layouts. Reuse its receipt rather than race a separate
            // metadata read against the names before obtaining the read grant.
            let owner=self.client.owner()?;
            let borrowed=self.rpc_async("tmp",json!({"operation":"borrow_tensors","owner":owner,"request":request,
                "operation_id":operation,"pool":pool,"names":wanted,"return_layout":true})).await
                .map_err(|error|match error {
                    DataFlowError::NotFound(message)=>DataFlowError::NotFound(
                        format!("{message}; request={request}, outputs={wanted:?}")),
                    error=>error,
                })?;
            let access=Arc::new(StateMutex::new(Some(Access::attach_async(&self.client,request,operation,d,true).await?)));
            // Build the whole batch before publishing any view. No consumer has
            // observed these grants yet, so failed construction can drain them.
            let prepared=async {
                // Deferred readers and providers without an inline receipt
                // retain the original bounded metadata query after attach.
                let layouts=match borrowed.get("layouts").filter(|layouts|!layouts.is_null()) {
                    Some(layouts)=>layouts.as_array().ok_or_else(||invalid("input reader descriptors"))?.clone(),
                    None=>self.client.tensor_layouts_async(owner,request,&wanted).await?,
                };
                if layouts.len()!=wanted.len() {return Err(invalid("input reader descriptor coverage"));}
                for (name,layout) in wanted.iter().zip(&layouts) {
                    let binding:omni_flow_data_flow_v2::tmp_param::TmpBinding=serde_json::from_value(layout["binding"].clone())?;
                    if binding.owner!=owner || binding.name!=format!("\0{request}:{name}") || binding.generation==0
                        || layout["allocation"]["location"]["pool"].as_str()!=Some(pool.as_str()) {
                        return Err(DataFlowError::Stale("input reader descriptor identity".into()));
                    }
                }
                let mut views=Vec::with_capacity(missing.len());
                for (index,layout) in layouts.iter().enumerate() {views.push(self.view_async(&pool,d,layout,access.clone(),index).await?);}
                Ok::<_,DataFlowError>(views)
            }.await;
            let views=match prepared {
                Ok(views)=>views,
                Err(error)=> {
                    access.lock_async().await.as_mut().ok_or_else(||invalid("input grant closed"))?.finish_async(d.map(|_|0)).await?;
                    self.wait_and_retire_tmp_async(request,operation).await?;
                    return Err(error);
                }
            };
            for (index,view) in missing.into_iter().zip(views) {
                cells[index].publish(operation,&view);ready.insert(names[index].clone(),view.clone());
                *entries[index]=Some(Entry {view,request,operation,access_state:EntryAccess::Reading,key:Value::Null,pool:pool.clone()});
            }
        }
        Ok(names.into_iter().map(|name|ResourceTensor {view:ready[&name].clone(),output_name:Some(name),peer_capabilities:vec![],allocation_index:0}).collect())
    }
    async fn export_completed_output_owned(&self,address:u64,requested:TensorSpec,device_name:&str,stream:Option<u64>)->Result<String> {
        self.check()?;let d=device(device_name)?;
        let cells={let state=self.state.lock();state.tmp.iter().map(|((r,n),c)|(*r,n.clone(),c.clone())).collect::<Vec<_>>()};
        for (request,name,cell) in cells {
            let Some(resource)=cell.published.get().and_then(|(_,view)|view.upgrade()) else {continue};
            if resource.device!=d {continue;}
            let Some(relative)=address.checked_sub(resource.address).and_then(|v|usize::try_from(v).ok()) else {continue};
            let mut spec=requested.clone();spec.offset=relative;
            if spec.validate(resource.bytes).is_err() || spec.offset<resource.spec.offset || spec.span_end()?>resource.spec.span_end()? {continue;}
            let cached=cell.lock_async().await;
            let Some(entry)=cached.as_ref().filter(|e|Arc::ptr_eq(&e.view,&resource) && e.access_state==EntryAccess::Writing) else {continue};
            let mut access=resource.access.lock_async().await;
            access.as_mut().ok_or_else(||invalid("completed output producer closed"))?.checkpoint_async(stream).await?;
            let operation=self.client.next_operation_id(request)?;
            let snapshot=tmp_publication::snapshot_name(&name,operation,None);
            let index=resource.allocation_index;
            let published=self.rpc_async("tmp",json!({"operation":"publish_completed_tensor","owner":self.client.owner()?,"request":request,"producer":entry.operation,"operation_id":operation,"index":index,"name":snapshot,"spec":spec})).await?;
            // Publication itself needs no local reader: the producer already
            // owns its mapping, and the canonical Tmp binding retains the
            // immutable pin. A real consumer lazily acquires its own read fence.
            let layout=json!({"binding":published["bindings"][0],"allocation":published["views"][0]["allocation"],"spec":spec});
            self.state.lock().aliases.insert((request,snapshot.clone()),snapshot.clone());
            return Ok(json!({"owner":self.client.owner()?,"request":request,"name":snapshot,"binding":layout["binding"],"allocation":layout["allocation"],"spec":spec,"view":spec,"compact":true,"endpoint":self.endpoint,"remote_address":self.remote_address}).to_string());
        }
        Err(invalid("completed tensor is not a live request output allocation"))
    }
    async fn export_output_owned(&self,address:u64,requested:TensorSpec,device_name:&str,stream:Option<u64>)->Result<Option<String>> {
        self.check()?;
        let d=device(device_name)?;
        let cells={let state=self.state.lock();state.tmp.iter().map(|((r,n),c)|(*r,n.clone(),c.clone())).collect::<Vec<_>>()};
        let mut located=None;
        for (request,name,cell) in cells {
            let Some(resource)=cell.published.get().and_then(|(_,view)|view.upgrade()) else {continue};
            if resource.device!=d {continue;}
            let Some(relative)=address.checked_sub(resource.address).and_then(|v|usize::try_from(v).ok()) else {continue};
            let mut view=requested.clone();view.offset=relative;
            if view.validate(resource.bytes).is_err() || view.offset<resource.spec.offset || view.span_end()?>resource.spec.span_end()? {continue;}
            // Only a matching immutable address range may wait for a producer
            // transition. Revalidate its original identity before using it.
            let cached=cell.lock_async().await;
            let Some(entry)=cached.as_ref().filter(|entry|Arc::ptr_eq(&entry.view,&resource)) else {continue};
            if entry.view.access.lock_async().await.is_none() {continue;}
            located=Some((request,name,view,resource));break;
        }
        let Some((request,name,view,resource))=located else {return Ok(None)};
        let sources=self.publish_tmp_views_owned(request,vec![(name,view)],stream).await?;
        // The located resource remains retained through snapshot publication.
        drop(resource);
        Ok(Some(sources.into_iter().next().ok_or_else(||invalid("missing output source"))?.to_string()))
    }
    async fn finish_output_owned(&self,request:u64,name:&str,stream:Option<u64>)->Result<()> {
            let name=self.output_name(request,name);
            self.check()?;
            // Completed outputs already hold their original batch read grant.
            // Check only the selected cell before taking the producer barrier;
            // repeat export must not lock every other output of this request.
            let selected={self.state.lock().tmp.get(&(request,name.clone())).cloned()}
                .ok_or_else(||invalid("temporary output missing"))?;
            let operation={let cached=selected.lock_async().await;let entry=cached.as_ref().ok_or_else(||invalid("temporary output not allocated"))?;
                if entry.access_state!=EntryAccess::Writing {return Ok(());}entry.operation};
            // A producer fence covers its batch, not every allocation owned by
            // this request. An independent pending batch cannot block export.
            let cells={let state=self.state.lock();let mut cells=state.tmp.iter().filter(|((r,_),cell)|*r==request
                && cell.published.get().is_some_and(|(batch,_)|*batch==operation))
                .map(|((_,n),c)|(n.clone(),c.clone())).collect::<Vec<_>>();cells.sort_by(|a,b|a.0.cmp(&b.0));cells};
            let mut entries=Vec::with_capacity(cells.len());for (_,cell) in &cells {entries.push(cell.lock_async().await);}
            let index=cells.iter().position(|(n,_)|n==&name).ok_or_else(||invalid("temporary output missing"))?;
            let entry=entries[index].as_ref().ok_or_else(||invalid("temporary output not allocated"))?;
            if entry.access_state!=EntryAccess::Writing {return Ok(());}
            let operation=entry.operation;let pool=entry.pool.clone();let d=entry.view.device;let access=entry.view.access.clone();
            access.lock_async().await.as_mut().ok_or_else(||invalid("temporary producer closed"))?.finish_async(stream).await?;
            // Keep the completed producer receipt until the replacement read
            // grant is attached. Cancellation can reject borrow_tensors after
            // this fence; cleanup must still be able to retire the old entry.
            self.wait_terminal_async(request,operation,false).await?;
            let names=cells.iter().zip(entries.iter()).filter_map(|((name,_),e)|e.as_ref().filter(|e|e.operation==operation).map(|_|name.clone())).collect::<Vec<_>>();
            let read_operation=self.client.next_operation_id(request)?;
            let borrowed=self.rpc_async("tmp",json!({"operation":"borrow_tensors","owner":self.client.owner()?,"request":request,"operation_id":read_operation,"pool":pool,"names":names,"return_layout":true})).await?;
            let mut reader=Access::attach_async(&self.client,request,read_operation,d,true).await?;
            let prepared=async {
                let layouts=match borrowed.get("layouts").filter(|layouts|!layouts.is_null()) {
                    Some(layouts)=>layouts.as_array().ok_or_else(||invalid("temporary reader descriptors"))?.clone(),
                    None=>self.client.tensor_layouts_async(self.client.owner()?,request,&names).await?,
                };
                if layouts.len()!=names.len() {return Err(invalid("temporary reader descriptor coverage"));}
                for (name,layout) in names.iter().zip(&layouts) {
                    let index=cells.iter().position(|(n,_)|n==name).ok_or_else(||invalid("temporary output missing"))?;
                    self.validate_tmp_layout_async(&entries[index].as_ref().unwrap().view,layout).await?;
                }
                Ok::<_,DataFlowError>(layouts)
            }.await;
            let layouts=match prepared {
                Ok(layouts)=>layouts,
                Err(error)=> {
                    // No consumer used this reader. Drain its original physical
                    // grant before retiring it; preserve the producer entry for
                    // normal owner cleanup, exactly as failed input preparation.
                    reader.finish_async(d.map(|_|0)).await?;
                    self.wait_terminal_async(request,read_operation,true).await?;
                    self.retire_tmp_async(request,&[read_operation]).await?;
                    return Err(error);
                }
            };
            *access.lock_async().await=Some(reader);
            for entry in entries.iter_mut().filter_map(|e|e.as_mut()).filter(|e|e.operation==operation) {entry.access_state=EntryAccess::Reading;entry.operation=read_operation;}
            self.retire_tmp_async(request,&[operation]).await?;
            // Cache only after the validated reader becomes the entry owner.
            for (name,layout) in names.iter().zip(layouts) {
                let index=cells.iter().position(|(n,_)|n==name).ok_or_else(||invalid("temporary output missing"))?;
                self.cache_tmp_layout_async(&entries[index].as_ref().unwrap().view,layout).await?;
            }
            Ok(())
    }
    async fn describe_tmp_view_async(&self,request:u64,name:&str,resource:&ResourceView)->Result<Value> {
        self.check()?;
        // Serialize descriptor capture with grant closure. A producer view
        // acquires its published binding only after finish_output replaced its
        // write grant with a real read grant; subsequent exports reuse it.
        let access=resource.access.lock_async().await;
        if access.is_none() {return Err(DataFlowError::Stale("temporary read grant closed".into()));}
        if let Some(layout)=resource.read_layout.lock().as_ref() {return Ok(layout.clone());}
        let layout=self.rpc_async("tmp",json!({"operation":"read_tensor","owner":self.client.owner()?,"request":request,"name":name})).await?;
        self.cache_tmp_layout_async(resource,layout).await
    }
    async fn cache_tmp_layout_async(&self,resource:&ResourceView,layout:Value)->Result<Value> {
        self.validate_tmp_layout_async(resource,&layout).await?;
        *resource.read_layout.lock()=Some(layout.clone());Ok(layout)
    }
    async fn validate_tmp_layout_async(&self,resource:&ResourceView,layout:&Value)->Result<()> {
        let slot=layout["allocation"]["slot"].as_u64().and_then(|v|usize::try_from(v).ok());
        let page_bytes=resource.mapping.as_ref().ok_or_else(||invalid("temporary tensor needs a pool mapping"))?.pool.lock_async().await.page_bytes();
        let offset=slot.and_then(|slot|slot.checked_mul(page_bytes));
        if layout["allocation"]!=resource.allocation || offset!=Some(resource.offset) || layout["allocation"]["bytes"].as_u64()!=Some(resource.bytes as u64)
            || layout["spec"]!=serde_json::to_value(&resource.spec)? || layout["binding"].is_null() {
            return Err(DataFlowError::Stale("temporary descriptor differs from held grant".into()));
        }
        Ok(())
    }
    async fn export_known_outputs_owned(&self,request:u64,names:Vec<String>,views:Vec<TensorSpec>,device_name:&str)->Result<String> {
        // Internal continuations retain descriptors as native values. Only
        // the public Python/ABI string boundary serializes this result.
        serde_json::to_string(&self.export_known_output_sources_owned(request,names,views,device_name).await?).map_err(Into::into)
    }
    async fn export_known_output_sources_owned(&self,request:u64,names:Vec<String>,views:Vec<TensorSpec>,device_name:&str)->Result<Vec<Value>> {
        if names.is_empty() || names.len()!=views.len() || names.len()>256 {return Err(invalid("known output name/view count"));}
        let mut unique=std::collections::HashSet::new();
        if names.iter().any(|name|!unique.insert(name)) {
            return Err(invalid("duplicate known output name"));
        }
        let physical=names.iter().map(|name|self.output_name(request,name)).collect::<Vec<_>>();
        let local={let state=self.state.lock();physical.iter().all(|name|state.tmp.contains_key(&(request,name.clone())))};
        if local {
            // This path only describes immutable yielded views; it does not
            // create a reader merely to serialize a descriptor.
            let expected=device(device_name)?;
            for name in &physical {
                let cell=self.state.lock().tmp.get(&(request,name.clone())).cloned().ok_or_else(||invalid("known output missing"))?;
                let entry=cell.lock_async().await;
                if entry.as_ref().is_some_and(|entry|entry.view.device!=expected) {return Err(invalid("known output device mismatch"));}
            }
            let complete={let state=self.state.lock();physical.iter().all(|name|state.tmp.get(&(request,name.clone())).is_some_and(|cell|cell.published.get().is_some()))};
            if complete {
                return self.publish_tmp_views_owned(request,physical.into_iter().zip(views).collect(),None).await;
            }
        }
        let mut sources=Vec::with_capacity(names.len());
        let handles=self.get_outputs_owned(request,names.clone(),device_name).await?;
        // Producer-backed inputs may not yet have a published descriptor.
        // Capture all missing layouts in one bounded RPC while holding their
        // original grants. Shared batch grants are locked exactly once.
        let mut accesses=handles.iter().map(|h|h.view.access.clone()).collect::<Vec<_>>();
        accesses.sort_by_key(|a|Arc::as_ptr(a) as usize);accesses.dedup_by(|a,b|Arc::ptr_eq(a,b));
        let mut guards=Vec::with_capacity(accesses.len());
        for access in &accesses {
            let guard=access.lock_async().await;
            if guard.is_none() {return Err(DataFlowError::Stale("temporary read grant closed".into()));}
            guards.push(guard);
        }
        let missing=handles.iter().enumerate().filter_map(|(i,h)|h.view.read_layout.lock().is_none().then_some(i)).collect::<Vec<_>>();
        let physical=missing.iter().map(|i|self.output_name(request,&names[*i])).collect::<Vec<_>>();
        let layouts=self.client.tensor_layouts_async(self.client.owner()?,request,&physical).await?;
        for (index,layout) in missing.into_iter().zip(layouts) {self.cache_tmp_layout_async(&handles[index].view,layout).await?;}
        drop(guards);
        for ((name,view),handle) in names.iter().zip(views).zip(handles) {
            let resource=&handle.view;
            if resource.device!=device(device_name)?
                || view.validate(resource.bytes).is_err() || view.offset<resource.spec.offset
                || view.span_end()?>resource.spec.span_end()? {
                return Err(invalid("known output view escapes copied tensor"));
            }
            let physical_name=self.output_name(request,name);
            let source={
                let layout=self.describe_tmp_view_async(request,&physical_name,resource).await?;
                let mut descriptor=json!({"owner":self.client.owner()?,"request":request,
                    "name":physical_name,"binding":layout["binding"],"allocation":layout["allocation"],
                    "spec":layout["spec"],"view":view,"endpoint":self.endpoint,
                    "remote_address":self.remote_address});
                if layout.get("compact").and_then(Value::as_bool).unwrap_or(false) {
                    descriptor["compact"]=Value::Bool(true);
                }
                if let Some(key)=resource.cache_key.lock().as_deref() {
                    descriptor["cache_key"]=Value::String(view_cache_key(key,&resource.spec,&view));
                }
                Ok::<_,DataFlowError>(descriptor)
            }?;
            sources.push(source);
        }
        Ok(sources)
    }
    async fn wait_and_retire_tmp_async(&self,request:u64,operation:u64)->Result<Value> {
        let receipt=self.wait_materialized_tmp_async(request,operation).await?;
        self.retire_materialized_tmp_async(request,operation).await?;
        Ok(receipt)
    }
    async fn wait_materialized_tmp_async(&self,request:u64,operation:u64)->Result<Value> {
        let diagnostic=omni_flow_data_flow_v2::sdk::history_diagnostics::Timer::wall(request,operation,"materialize.terminal_wait");
        let receipt=self.wait_terminal_async(request,operation,false).await;
        diagnostic.finish(receipt.is_ok());receipt
    }
    async fn retire_materialized_tmp_async(&self,request:u64,operation:u64)->Result<()> {
        let diagnostic=omni_flow_data_flow_v2::sdk::history_diagnostics::Timer::wall(request,operation,"materialize.retire");
        let retired=self.retire_tmp_async(request,&[operation]).await;
        diagnostic.finish(retired.is_ok());retired
    }
}

#[path="input.rs"]
mod input;
#[path="output.rs"]
mod output;
#[path="wrapping.rs"]
mod wrapping;

#[path="cleanup.rs"]
pub(crate) mod cleanup;

#[path="producer_finish.rs"]
mod producer_finish;
#[path="tmp_publication.rs"] mod tmp_publication;
