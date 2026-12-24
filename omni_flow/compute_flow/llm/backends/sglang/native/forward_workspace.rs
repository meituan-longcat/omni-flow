//! Parent numerical transport over original request-owned workspace allocations.
//! This is an immutable projection of NativeWorkspace, never a second MM owner.
use super::*;
use super::workspace::{NativeWorkspace,WorkspaceLayout};
use crate::grant::{GrantTransferBinding,PreparedGrantTransfer,TensorCopy};
use crate::sequence_cleanup::Failure;
use omni_native_runtime::{bindings::business_abi::Executor,cuda_stream::CudaStreams};
use pyo3::types::{PyDict,PyList,PyTuple};
use std::collections::{BTreeMap,BTreeSet};
use serde_json::Map;
use omni_flow_data_flow_v2::weight_share::Dtype;

#[derive(Clone)]
enum ParentTransport {
    Engine(omni_flow_llm_engine::control::ControlClient),
    Resident(Arc<omni_native_runtime::subprocess::ComputeGroup>),
}
impl ParentTransport {
    fn capture(rpc:Option<&omni_native_runtime::bindings::adapters::zmq_rpc::NativeZmqRpc>,
        group:Option<&omni_native_runtime::bindings::adapters::subprocess::NativeComputeGroup>,
        participants:Option<Vec<u64>>,tp_size:usize)->PyResult<Self> {
        match (rpc,group) {
            (Some(rpc),None)=>Ok(Self::Engine(omni_flow_llm_engine::control::ControlClient::new(rpc.handle(),participants,tp_size).map_err(error)?)),
            (None,Some(group)) if participants.is_none()&&group.handle().size()==tp_size=>Ok(Self::Resident(group.handle())),
            _=>Err(PyValueError::new_err("workspace requires exactly one original transport and its exact participant geometry")),
        }
    }
    async fn command(&self,command:&str,parameters:Map<String,Value>)->NativeResult<()> {
        match self {
            Self::Engine(control)=>control.exchange(command,parameters).await.map(|_|()),
            Self::Resident(group)=>{
                let payload=if command=="external_forward" {
                    omni_flow_llm_engine::control::resident_forward_command(parameters)?
                }else {
                    let command=match command {"external_workspace_prepare"=>"prepare_workspace","external_workspace_release"=>"release_workspace",other=>other};
                    serde_json::to_vec(&json!({"version":1,"command":command,"arguments":parameters}))?
                };
                let replies=group.exchange_wait(vec![payload;group.size()]).await
                    .map_err(|e|DataFlowError::Quarantined(e.to_string()))?.await
                    .ok_or_else(||DataFlowError::Quarantined("resident completion lost".into()))?
                    .map_err(|e|DataFlowError::Quarantined(e.to_string()))?;
                if replies.len()!=group.size() {return Err(DataFlowError::Quarantined("resident reply coverage differs".into()));}
                confirm_resident_replies(&replies)

            },
        }
    }
    async fn prepare(&self,parameters:Map<String,Value>)->NativeResult<()> {
        match self {
            Self::Engine(control)=>control.prepare_external_workspace(parameters).await,
            Self::Resident(_)=>self.command("external_workspace_prepare",parameters).await,
        }
    }
}
/// Decode EVERY rank before choosing a settled business error. Unknown or
/// malformed physical envelopes take precedence over any earlier failure.
fn confirm_resident_replies(replies:&[Vec<u8>])->NativeResult<()> {
    if replies.is_empty(){return Err(DataFlowError::Quarantined("resident reply coverage absent".into()));}
    let mut failures=Vec::new();let mut unknown=Vec::new();
    for reply in replies {
        let value=match serde_json::from_slice::<Value>(reply) {Ok(value)=>value,Err(error)=>{unknown.push(error.to_string());continue;}};
        if value.get("version")!=Some(&Value::from(1))||value.get("completed")!=Some(&Value::Bool(true))
            || value.get("unconfirmed").is_some_and(|v|v!=&Value::Bool(false)) {
            unknown.push("resident physical completion envelope invalid or unconfirmed".into());continue;
        }
        match value.get("success") {
            // Original v1 workers emit completed=true ONLY after the actual
            // endpoint joined successfully. Preserve that explicit contract.
            None|Some(Value::Bool(true))=>{},
            Some(Value::Bool(false))=>match value.get("message").and_then(Value::as_str) {
                Some(message)=>failures.push(message.to_owned()),None=>unknown.push("resident failure diagnostic absent".into()),
            },
            _=>unknown.push("resident success classification invalid".into()),
        }
    }
    if !unknown.is_empty(){return Err(DataFlowError::Quarantined(unknown.join("; ")));}
    if failures.is_empty(){Ok(())}else{Err(DataFlowError::OperationFailed(failures.join("; ")))}
}
/// Immutable cleanup capability on the original Workspace state. It adds no
/// pending queue or resource state: canonical Resources can finish the exact
/// same remote participant set when a caller drops its numerical projection.
pub(super) struct WorkspaceRelease {workspace:NativeForwardWorkspace,transport:ParentTransport}
impl WorkspaceRelease {
    pub(super) async fn retire_owned(&self,streams:&HashMap<u32,u64>)->std::result::Result<(),Failure> {
        let actual=self.workspace.original_owners().iter().map(|owner| {
            device(&owner.inner.bundle.device).map_err(Failure::from)?.map(|ordinal|
                streams.get(&ordinal).copied().ok_or_else(||Failure::from(invalid("workspace retirement lacks its original device stream")))).transpose()
        }).collect::<std::result::Result<Vec<_>,Failure>>()?;
        self.workspace.worker_control(self.transport.clone(),Value::Null,true,actual).await
    }
}
type NativeResult<T> = omni_flow_data_flow_v2::types::Result<T>;
#[derive(Clone)]
struct Arena {owners:Vec<NativeWorkspace>, input:usize, output:usize}
#[pyclass(name="NativeForwardWorkspace")]
#[derive(Clone)]
pub(crate) struct NativeForwardWorkspace {
    arenas:Vec<Arena>, devices:Vec<String>, output_rank:usize,
    executor:Arc<Executor>, executor_identity:usize, streams:Option<CudaStreams>, pid:u32,
    layouts:Value, slots:Value,
}
struct Leaf {tensor:Py<PyAny>, spec:TensorSpec,stream:Option<u64>}
enum Tree {Leaf(usize),Scalar(Value),Array(Vec<Tree>),Object(BTreeMap<String,Tree>)}
struct Capture {tree:Tree,leaves:Vec<Leaf>, output:Option<Leaf>}
struct Packed {inputs:Value,output:Value,transfers:Vec<(NativeWorkspace,PreparedGrantTransfer)>}
fn checked_align(n:usize)->NativeResult<usize> {n.checked_add(255).map(|n|n/256*256).ok_or_else(||invalid("workspace offset overflow"))}
fn stream(reader:Option<&CudaStreams>,ordinal:Option<u32>)->PyResult<Option<u64>> {
    ordinal.map(|d|reader.ok_or_else(||PyRuntimeError::new_err("CUDA workspace requires startup-bound native stream reader"))?
        .capture(&[d]).map(|v|v[&d]).map_err(PyRuntimeError::new_err)).transpose()
}
fn capture_leaf(py:Python<'_>,value:Py<PyAny>,reader:Option<&CudaStreams>)->PyResult<Leaf> {
    let dev=value.bind(py).getattr("device")?;
    let dev_type = dev.getattr("type")?.extract::<String>()?;
    let ordinal = if dev_type == "cpu" {
        None
    } else if omni_native_runtime::accelerator::AcceleratorKind::is_known(&dev_type) {
        Some(dev.getattr("index")?.extract::<u32>()?)
    } else {
        return Err(PyValueError::new_err(format!(
            "unsupported workspace tensor device type '{dev_type}'"
        )));
    };
    let actual=stream(reader,ordinal)?;
    let copy=TensorCopy::capture(py,value,actual,false)?;
    let spec=copy.pending_spec()?.clone();let (tensor,_,_,_)=copy.into_pending_parts()?;
    Ok(Leaf{tensor,spec,stream:actual})
}
fn capture(py:Python<'_>,values:&Bound<'_,PyAny>,output:Option<TensorSpec>,output_device:&str,
    reader:Option<&CudaStreams>)->PyResult<Capture> {
    fn visit(py:Python<'_>,value:&Bound<'_,PyAny>,tensor:&Bound<'_,PyAny>,reader:Option<&CudaStreams>,
        leaves:&mut Vec<Leaf>,active:&mut BTreeSet<usize>,depth:usize)->PyResult<Tree> {
        if depth>128 {return Err(PyValueError::new_err("workspace input nesting exceeds 128"));}
        if value.is_instance(tensor)? {let index=leaves.len();leaves.push(capture_leaf(py,value.clone().unbind(),reader)?);return Ok(Tree::Leaf(index));}
        let container=value.downcast::<PyDict>().is_ok()||value.downcast::<PyList>().is_ok()||value.downcast::<PyTuple>().is_ok();
        if !container {return Ok(Tree::Scalar(crate::value::capture(value)?));}
        let id=value.as_ptr() as usize;
        if !active.insert(id) {return Err(PyValueError::new_err("cyclic workspace inputs"));}
        let result=if let Ok(values)=value.downcast::<PyDict>() {
            let mut fields=BTreeMap::new();for (key,value) in values.iter(){fields.insert(key.extract::<String>()?,visit(py,&value,tensor,reader,leaves,active,depth+1)?);}Tree::Object(fields)
        }else {
            Tree::Array(value.try_iter()?.map(|value|visit(py,&value?,tensor,reader,leaves,active,depth+1)).collect::<PyResult<Vec<_>>>()?)
        };
        active.remove(&id);Ok(result)
    }
    let torch=py.import("torch")?;let tensor=torch.getattr("Tensor")?;
    let mut leaves=Vec::new();let tree=visit(py,values,&tensor,reader,&mut leaves,&mut BTreeSet::new(),0)?;
    let output=output.map(|spec| {
        // Allocation is numerical storage only, not an MM resource. No grant
        // view or allocator callback is exported to the numerical interpreter.
        let dtype_name=serde_json::to_value(spec.dtype).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let dtype=match dtype_name.as_str().unwrap_or("") {
            "u8"=>"uint8","i8"=>"int8","u16"=>"uint16","i16"=>"int16","u32"=>"uint32","i32"=>"int32","u64"=>"uint64","i64"=>"int64",
            "f16"=>"float16","bf16"=>"bfloat16","f32"=>"float32","f64"=>"float64","bool"=>"bool",other=>other,
        };
        let kwargs=PyDict::new(py);kwargs.set_item("dtype",torch.getattr(dtype)?)?;kwargs.set_item("device",output_device)?;
        let value=torch.getattr("empty")?.call((spec.shape.clone(),),Some(&kwargs))?.unbind();
        capture_leaf(py,value,reader)
    }).transpose()?;
    Ok(Capture{tree,leaves,output})
}
async fn run_all_state_transfers<G: std::ops::DerefMut<Target = super::workspace::WorkspaceState> + Send>(
    states: &mut [G],
    label: &'static str,
) -> Option<Failure> {
    if states.len() <= 1 {
        for state in states.iter_mut() {
            let mut failures = Vec::new();
            for transfer in &mut state.transfers {
                if let Err(failure) = transfer.run_owned().await {
                    failures.push(failure);
                }
            }
            let confirmed = state.transfers.iter().all(PreparedGrantTransfer::physical_confirmed);
            if let Err(failure) = Failure::combine(label, failures, false) {
                if !confirmed {
                    state.failure = Some(failure.clone());
                }
                return Some(failure);
            }
        }
        return None;
    }
    let count = states.len();
    let futs: Vec<_> = states.iter_mut().map(|state| {
        async move {
            let mut failures = Vec::new();
            for transfer in &mut state.transfers {
                if let Err(failure) = transfer.run_owned().await {
                    failures.push(failure);
                }
            }
            let confirmed = state.transfers.iter().all(PreparedGrantTransfer::physical_confirmed);
            if let Err(failure) = Failure::combine(label, failures, false) {
                if !confirmed {
                    state.failure = Some(failure.clone());
                }
                return Err(failure);
            }
            Ok(())
        }
    }).collect();
    let results = omni_native_runtime::task::collect_bounded(
        futs,
        std::num::NonZeroUsize::new(count).unwrap(),
    ).await;
    results.into_iter().find_map(std::result::Result::err)
}
impl NativeForwardWorkspace {
    fn check(&self)->NativeResult<()> {
        if self.pid!=std::process::id() {return Err(DataFlowError::Quarantined("workspace projection inherited across fork".into()));}Ok(())
    }
    fn original_owners(&self)->Vec<NativeWorkspace> {
        let mut owners=self.arenas.iter().flat_map(|a|a.owners.iter().cloned()).collect::<Vec<_>>();
        owners.sort_by_key(|o|Arc::as_ptr(&o.inner) as usize);owners
    }
    fn caps(&self)->NativeResult<Vec<Vec<Value>>> {
        let mut result=vec![Vec::new();self.devices.len()];
        for arena in &self.arenas {for (index,device) in self.devices.iter().enumerate() {
            let owner=arena.owners.iter().find(|owner|owner.inner.bundle.device==*device).ok_or_else(||invalid("workspace physical device absent"))?;
            let local=self.devices[..index].iter().filter(|candidate|*candidate==device).count();
            result[index].push(owner.peer_capabilities_owned().get(local).ok_or_else(||invalid("workspace peer roster differs"))?.clone());
        }}Ok(result)
    }
    fn segments(&self,mut offset:usize,mut bytes:usize,output:bool)->NativeResult<Vec<(usize,usize,usize)>> {
        let mut segments=Vec::new();
        for (index,arena) in self.arenas.iter().enumerate() {
            let capacity=if output {arena.output}else{arena.input};
            if offset>=capacity {offset-=capacity;continue;}
            let count=bytes.min(capacity-offset);
            if count!=0 {segments.push((index,offset,count));bytes-=count;}offset=0;if bytes==0 {break;}
        }
        if bytes!=0 {return Err(invalid("physical batch exceeds prepared workspace capacities"));}Ok(segments)
    }
    fn view(cap:&Value,index:usize,spec:&TensorSpec,device:&str)->Value {
        json!({"native_tmp":{"capability":cap,"index":index,"spec":spec,"read_only":false,"prepared":true},"shape":spec.shape,"device":device})
    }
    /// Complete capacity/layout validation before output allocation, original
    /// grant reservation, or the first transfer. Input errors precede output
    /// bounds, matching the original pack contract.
    fn validate_capture(&self,capture:&Capture,output:Option<&TensorSpec>)->NativeResult<()> {
        let mut offset=0;
        for leaf in &capture.leaves {
            offset=checked_align(offset)?;
            let mut spec=leaf.spec.clone();spec.offset=offset;
            let bytes=if self.arenas.len()==1 {spec.span_end()?-offset}else{spec.byte_len()?};
            self.segments(offset,bytes,false)?;
            offset=offset.checked_add(bytes).ok_or_else(||invalid("workspace offset overflow"))?;
        }
        if let Some(spec)=output {
            if spec.offset!=0 || !spec.strides.is_empty() {return Err(invalid("workspace output requires a contiguous numerical shape"));}
            self.segments(0,spec.byte_len()?,true)?;
        }
        Ok(())
    }
    fn wire(&self,segments:&[(usize,usize,usize)],spec:&TensorSpec,rank:usize,output:bool,caps:&[Vec<Value>])->Value {
        if self.arenas.len()==1 {
            return Self::view(&caps[rank][0],usize::from(output),spec,&self.devices[rank]);
        }
        let parts=segments.iter().map(|&(index,offset,count)| {
            let mut bytes=TensorSpec::contiguous(Dtype::U8,vec![count]);bytes.offset=offset;
            Self::view(&caps[rank][index],usize::from(output),&bytes,&self.devices[rank])
        }).collect::<Vec<_>>();
        json!({"native_composite":{"segments":parts,"shape":spec.shape,"dtype":spec.dtype,"write_only":output}})
    }
    fn plan(&self,py:Python<'_>,capture:&Capture)->PyResult<Packed> {
        self.check().map_err(error)?;
        let caps=self.caps().map_err(error)?;let mut offset=0;
        let mut bindings:BTreeMap<usize,(NativeWorkspace,Vec<GrantTransferBinding>)>=BTreeMap::new();
        let mut wires=Vec::new();
        for leaf in &capture.leaves {
            offset=checked_align(offset).map_err(error)?;
            let mut spec=leaf.spec.clone();spec.offset=offset;
            let bytes=if self.arenas.len()==1 {spec.span_end().map_err(error)?-offset}else{spec.byte_len().map_err(error)?};
            let segments=self.segments(offset,bytes,false).map_err(error)?;
            offset=offset.checked_add(bytes).ok_or_else(||PyValueError::new_err("workspace offset overflow"))?;
            for device in self.devices.iter().collect::<BTreeSet<_>>() {
                let mut logical=0;
                for &(arena_index,offset,count) in &segments {
                    let owner=self.arenas[arena_index].owners.iter().find(|o|o.inner.bundle.device==*device).unwrap();
                    let key=Arc::as_ptr(&owner.inner) as usize;
                    let entry=bindings.entry(key).or_insert_with(||(owner.clone(),Vec::new()));
                    let (target,window)=if self.arenas.len()==1 {(spec.clone(),None)}else {
                        let mut target=TensorSpec::contiguous(Dtype::U8,vec![count]);target.offset=offset;
                        (target,Some((logical,count)))
                    };
                    entry.1.push(GrantTransferBinding{tensor:leaf.tensor.clone_ref(py),index:0,spec:target,stream:leaf.stream,logical_window:window});logical+=count;
                }
            }
            wires.push(json!({"__native_consumers__":(0..self.devices.len()).map(|rank|self.wire(&segments,&spec,rank,false,&caps)).collect::<Vec<_>>()}));
        }
        fn encode(tree:&Tree,wires:&[Value])->Value {match tree {
            Tree::Leaf(index)=>wires[*index].clone(),Tree::Scalar(value)=>value.clone(),
            Tree::Array(values)=>Value::Array(values.iter().map(|value|encode(value,wires)).collect()),
            Tree::Object(values)=>Value::Object(values.iter().map(|(key,value)|(key.clone(),encode(value,wires))).collect()),
        }}
        let output=if let Some(leaf)=&capture.output {
            let segments=self.segments(0,leaf.spec.byte_len().map_err(error)?,true).map_err(error)?;
            self.wire(&segments,&leaf.spec,self.output_rank,true,&caps)
        }else{Value::Null};
        let transfers=bindings.into_values().map(|(owner,bindings)| {
            let actual=stream(self.streams.as_ref(),device(&owner.inner.bundle.device).map_err(error)?)?;
            let transfer=PreparedGrantTransfer::capture(py,owner.inner.grant.clone(),bindings,actual,false)?;Ok((owner,transfer))
        }).collect::<PyResult<Vec<_>>>()?;
        Ok(Packed{inputs:encode(&capture.tree,&wires),output,transfers})
    }
    fn restore(&self,py:Python<'_>,output:&Leaf)->PyResult<Vec<(NativeWorkspace,PreparedGrantTransfer)>> {
        let segments=self.segments(0,output.spec.byte_len().map_err(error)?,true).map_err(error)?;
        let mut logical=0;let mut result=Vec::new();
        for (arena_index,offset,count) in segments {
            let owner=self.arenas[arena_index].owners.iter().find(|o|o.inner.bundle.device==self.devices[self.output_rank]).unwrap();
            let (spec,window)=if self.arenas.len()==1 {(output.spec.clone(),None)}else {
                let mut spec=TensorSpec::contiguous(Dtype::U8,vec![count]);spec.offset=offset;(spec,Some((logical,count)))
            };
            let binding=GrantTransferBinding{tensor:output.tensor.clone_ref(py),index:1,spec,stream:output.stream,logical_window:window};
            let transfer=PreparedGrantTransfer::capture(py,owner.inner.grant.clone(),vec![binding],output.stream,true)?;
            result.push((owner.clone(),transfer));logical+=count;
        }Ok(result)
    }
}

#[pyfunction]
#[pyo3(signature=(resources,request,devices,input_bytes,output_bytes,output_rank,executor,event_loop,port,streams=None,serving_request=None,serving_epoch=None,forward_layouts=None,slot_bindings=None))]
pub(crate) fn prepare_forward_workspace_async(py:Python<'_>,resources:&NativeResources,request:u64,
    devices:Vec<String>,input_bytes:usize,output_bytes:usize,output_rank:usize,executor:&Bound<'_,PyAny>,
    event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
    streams:Option<&omni_native_runtime::bindings::cuda_stream::Streams>,serving_request:Option<u64>,serving_epoch:Option<u64>,
    forward_layouts:Option<&Bound<'_,PyAny>>,slot_bindings:Option<&Bound<'_,PyAny>>)->PyResult<Py<PyAny>> {
    if devices.is_empty()||devices.len()>256||output_rank>=devices.len()||input_bytes==0 {return Err(PyValueError::new_err("workspace requires bounded capacities and a valid consumer topology"));}
    for name in &devices {device(name).map_err(error)?;}
    let declarations=forward_layouts.map(crate::value::capture).transpose()?.unwrap_or_else(||json!([]));
    let slots=slot_bindings.map(crate::value::capture).transpose()?.unwrap_or(Value::Null);
    if !declarations.is_array(){return Err(PyValueError::new_err("forward layouts must be an array"));}
    let streams=streams.map(|s|s.reader());
    if devices.iter().any(|d|d!="cpu")&&streams.is_none() {return Err(PyValueError::new_err("CUDA workspace requires startup-bound stream reader"));}
    let executor_identity=executor.as_ptr() as usize;
    let executor=Executor::import(executor)?;let resources=resources.clone();let serving=resources.serving_borrow(serving_request,serving_epoch)?;
    let mut unique=Vec::new();for d in &devices {if !unique.contains(d) {unique.push(d.clone());}}
    let layouts=unique.iter().map(|d| {
        let mut names=vec!["execution-input".into()];let mut specs=vec![TensorSpec::contiguous(Dtype::I64,vec![input_bytes.div_ceil(8)])];
        if *d==devices[output_rank]&&output_bytes!=0 {names.push("execution-output".into());specs.push(TensorSpec::contiguous(Dtype::I64,vec![output_bytes.div_ceil(8)]));}
        WorkspaceLayout{names,specs,device:d.clone(),participants:1+devices.iter().filter(|candidate|*candidate==d).count()}
    }).collect();
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
        let owners=resources.prepare_workspaces_owned(request,layouts,serving).await?;
        Ok(NativeForwardWorkspace{arenas:vec![Arena{owners,input:input_bytes,output:output_bytes}],devices,output_rank,executor,executor_identity,streams,pid:std::process::id(),layouts:declarations,slots})
    },|workspace,py|Ok(Py::new(py,workspace)?.into_any()),error,||Ok(()))
}

fn numerical_failure(py:Python<'_>,error:PyErr)->Failure {
    let diagnostic=omni_native_runtime::bindings::python::error_diagnostic(py,&error,&[]);
    let unknown=crate::endpoint_completion::numerical_error_unconfirmed(py,Some(&error));
    let primary=Failure::from(DataFlowError::OperationFailed(diagnostic));
    match unknown {
        Ok(false)=>primary,
        Ok(true)=>Failure::Group("workspace numerical boundary unconfirmed",vec![primary,
            Failure::from(DataFlowError::Quarantined("typed numerical exception graph contains an unconfirmed completion".into()))]),
        Err(classification)=>Failure::Group("workspace numerical error classification failed",vec![primary,
            Failure::from(DataFlowError::Quarantined(omni_native_runtime::bindings::python::error_diagnostic(py,&classification,&[])))]),
    }
}
async fn numerical<T:Send+'static>(executor:&Arc<Executor>,
    operation:impl for<'py> FnOnce(Python<'py>)->PyResult<T>+Send+'static)->std::result::Result<T,Failure> {
    match executor.call(move |py|Ok(operation(py).map_err(|error|numerical_failure(py,error)))).await {
        Some(Ok(value))=>value,
        _=>Err(Failure::from(DataFlowError::Quarantined("workspace numerical executor observation lost".into()))),
    }
}
fn unconfirmed(failure:&Failure)->bool {
    match failure {
        Failure::Native(error)=>matches!(error.as_ref(),DataFlowError::Quarantined(_)),
        Failure::Group(_,children)=>children.iter().any(unconfirmed),
        Failure::Python(_)=>true,
    }
}
macro_rules! numerical_observed {
    ($states:ident,$future:expr)=> {
        match $future.await {
            Ok(value)=>value,
            Err(error)=>{if unconfirmed(&error){for state in &mut $states {state.failure=Some(error.clone());}}return Err(error);}
        }
    };
}
#[pymethods]
impl NativeForwardWorkspace {
    #[getter] fn input_bytes(&self)->usize {self.arenas.iter().map(|a|a.input).sum()}
    #[getter] fn output_bytes(&self)->usize {self.arenas.iter().map(|a|a.output).sum()}
    #[getter] fn devices(&self)->Vec<String> {self.devices.clone()}
    #[getter] fn output_device(&self)->String {self.devices[self.output_rank].clone()}
    #[getter] fn peer_capabilities(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        crate::value::project(py,&serde_json::to_value(self.caps().map_err(error)?).map_err(|e|PyValueError::new_err(e.to_string()))?).map(Bound::unbind)
    }
    #[getter] fn output_capability(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        if self.arenas.len()!=1 {return Err(PyValueError::new_err("composite output requires its complete segment descriptors"));}
        crate::value::project(py,&self.caps().map_err(error)?[self.output_rank][0]).map(Bound::unbind)
    }
    #[getter] fn input_capabilities(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let caps=self.caps().map_err(error)?;
        let rows=if self.arenas.len()==1 {caps.into_iter().map(|mut c|c.remove(0)).collect::<Vec<_>>()}else{caps.into_iter().map(Value::Array).collect()};
        crate::value::project(py,&Value::Array(rows)).map(Bound::unbind)
    }
    #[getter] fn owners(&self)->Vec<NativeWorkspace> {self.original_owners()}
    #[getter] fn forward_layouts(&self,py:Python<'_>)->PyResult<Py<PyAny>> {crate::value::project(py,&self.layouts).map(Bound::unbind)}
    #[getter] fn slot_bindings(&self,py:Python<'_>)->PyResult<Py<PyAny>> {crate::value::project(py,&self.slots).map(Bound::unbind)}
    #[staticmethod]
    fn composite(py:Python<'_>,workspaces:Vec<PyRef<'_,NativeForwardWorkspace>>,slots:&Bound<'_,PyAny>)->PyResult<Self> {
        let first=workspaces.first().ok_or_else(||PyValueError::new_err("composite workspace requires prepared requests"))?;
        let mut arenas=Vec::new();let mut seen=BTreeSet::new();
        for workspace in &workspaces {
            workspace.check().map_err(error)?;
            if workspace.devices!=first.devices||workspace.output_rank!=first.output_rank||workspace.executor_identity!=first.executor_identity {
                return Err(PyValueError::new_err("composite workspace topology or numerical executor differs"));
            }
            for arena in &workspace.arenas {for owner in &arena.owners {
                if !seen.insert(Arc::as_ptr(&owner.inner) as usize) {return Err(PyValueError::new_err("composite workspace duplicates an original allocation"));}
            }arenas.push(arena.clone());}
        }
        arenas.iter().try_fold(0usize,|n,a|n.checked_add(a.input).ok_or_else(||PyValueError::new_err("composite input capacity overflow")))?;
        arenas.iter().try_fold(0usize,|n,a|n.checked_add(a.output).ok_or_else(||PyValueError::new_err("composite output capacity overflow")))?;
        // Element boundaries were allowed by the original byte-composite wire.
        // Actual tensor element checks occur before any transfer submission.
        let _=py;
        Ok(Self{arenas,devices:first.devices.clone(),output_rank:first.output_rank,executor:first.executor.clone(),executor_identity:first.executor_identity,streams:first.streams.clone(),pid:first.pid,layouts:json!([]),slots:crate::value::capture(slots)?})
    }
    #[pyo3(signature=(capabilities,event_loop,port,rpc=None,group=None,participants=None,tp_size=1))]
    fn prepare_async(&self,py:Python<'_>,capabilities:&Bound<'_,PyAny>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        rpc:Option<&omni_native_runtime::bindings::adapters::zmq_rpc::NativeZmqRpc>,
        group:Option<&omni_native_runtime::bindings::adapters::subprocess::NativeComputeGroup>,
        participants:Option<Vec<u64>>,tp_size:usize)->PyResult<Py<PyAny>> {
        self.check().map_err(error)?;let capabilities=crate::value::capture(capabilities)?;
        let control=ParentTransport::capture(rpc,group,participants,tp_size)?;
        let actual=owners_streams(self)?;let workspace=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {workspace.worker_control(control,capabilities,false,actual).await},|(),py|Ok(py.None()),Failure::into_python,||Ok(()))
    }
    #[pyo3(signature=(event_loop,port,rpc=None,group=None,participants=None,tp_size=1,kv_capabilities=None))]
    fn release_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        rpc:Option<&omni_native_runtime::bindings::adapters::zmq_rpc::NativeZmqRpc>,
        group:Option<&omni_native_runtime::bindings::adapters::subprocess::NativeComputeGroup>,
        participants:Option<Vec<u64>>,tp_size:usize,kv_capabilities:Option<&Bound<'_,PyAny>>)->PyResult<Py<PyAny>> {
        self.check().map_err(error)?;
        let kv=match kv_capabilities {Some(v)=>crate::value::capture(v)?,None=>Value::Null};
        let control=ParentTransport::capture(rpc,group,participants,tp_size)?;
        let actual=owners_streams(self)?;let workspace=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {workspace.worker_control(control,kv,true,actual).await},|(),py|Ok(py.None()),Failure::into_python,||Ok(()))
    }
    #[pyo3(signature=(values,event_loop,port,output_spec=None))]
    fn pack_async(&self,py:Python<'_>,values:Py<PyAny>,event_loop:Py<PyAny>,
        port:&omni_native_runtime::bindings::future::NativeCompletionPort,output_spec:Option<&Bound<'_,PyAny>>)->PyResult<Py<PyAny>> {
        self.check().map_err(error)?;
        let output=output_spec.map(|spec|crate::value::capture(spec).and_then(|value|serde_json::from_value::<TensorSpec>(value).map_err(|e|PyValueError::new_err(e.to_string())))).transpose()?;
        // Source stream TLS belongs to this actual submitting thread, not the
        // fixed allocation executor. Capture metadata only, before suspension.
        let sources=capture(py,values.bind(py),None,"cpu",self.streams.as_ref())
            .map_err(|error|numerical_failure(py,error));
        let workspace=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            let owners=workspace.original_owners();let mut states=Vec::new();
            for owner in &owners {let state=owner.inner.state.lock_async().await;state.check().map_err(Failure::from)?;states.push(state);}
            let executor=workspace.executor.clone();let projection=workspace.clone();
            let mut captured=match sources {Ok(value)=>value,Err(error)=>{if unconfirmed(&error){for state in &mut states {state.failure=Some(error.clone());}}return Err(error);}};
            workspace.validate_capture(&captured,output.as_ref()).map_err(Failure::from)?;
            let captured=numerical_observed!(states,numerical(&executor,move|py| {
                captured.output=capture(py,py.None().bind(py),output,&projection.devices[projection.output_rank],projection.streams.as_ref())?.output;Ok(captured)
            }));
            let captured=Arc::new(captured);let projection=workspace.clone();
            let mut packed=numerical_observed!(states,numerical(&executor,move|py|projection.plan(py,&captured)));
            for (owner,transfer) in packed.transfers.drain(..) {
                let index=owners.iter().position(|o|Arc::ptr_eq(&o.inner,&owner.inner)).unwrap();states[index].transfers.push(transfer);
            }
            let failed = run_all_state_transfers(&mut states, "parent workspace pack failed").await;
            for state in &mut states {state.transfers.retain(|transfer|!transfer.physical_confirmed());}
            if let Some(failure)=failed {return Err(failure);}
            Ok((packed.inputs,packed.output))
        },|(inputs,output),py|Ok((crate::value::project(py,&inputs)?,crate::value::project(py,&output)?).into_pyobject(py)?.into_any().unbind()),Failure::into_python,||Ok(()))
    }
    fn result_async(&self,py:Python<'_>,output_spec:&Bound<'_,PyAny>,event_loop:Py<PyAny>,
        port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        self.check().map_err(error)?;
        let output:TensorSpec=serde_json::from_value(crate::value::capture(output_spec)?).map_err(|e|PyValueError::new_err(e.to_string()))?;
        if output.offset!=0 || !output.strides.is_empty() {return Err(PyValueError::new_err("workspace output requires a contiguous numerical shape"));}
        self.segments(0,output.byte_len().map_err(error)?,true).map_err(error)?;
        let workspace=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            let owners=workspace.original_owners();let mut states=Vec::new();
            for owner in &owners {let state=owner.inner.state.lock_async().await;state.check().map_err(Failure::from)?;states.push(state);}
            let executor=workspace.executor.clone();let projection=workspace.clone();
            let captured=Arc::new(numerical_observed!(states,numerical(&executor,move|py|capture(py,py.None().bind(py),Some(output),&projection.devices[projection.output_rank],projection.streams.as_ref()))));
            let projection=workspace.clone();let output=captured.clone();
            let restore=numerical_observed!(states,numerical(&executor,move|py|projection.restore(py,output.output.as_ref().unwrap())));
            for (owner,transfer) in restore {let index=owners.iter().position(|o|Arc::ptr_eq(&o.inner,&owner.inner)).unwrap();states[index].transfers.push(transfer);}
            let failed = run_all_state_transfers(&mut states, "parent workspace readback failed").await;
            for state in &mut states {state.transfers.retain(|transfer|!transfer.physical_confirmed());}
            if let Some(failure)=failed {return Err(failure);}
            numerical(&executor,move|py|Ok(captured.output.as_ref().unwrap().tensor.clone_ref(py))).await
        },|tensor,_|Ok(tensor),Failure::into_python,||Ok(()))
    }
    #[staticmethod]
    fn close_many_async(py:Python<'_>,workspaces:Vec<NativeForwardWorkspace>,event_loop:Py<PyAny>,
        port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let mut entries=BTreeMap::new();let mut failures=Vec::new();
        for workspace in workspaces {
            workspace.check().map_err(error)?;
            let streams=match owners_streams(&workspace) {Ok(streams)=>streams,Err(error)=>{failures.push(numerical_failure(py,error));continue;}};
            for (owner,stream) in workspace.original_owners().into_iter().zip(streams) {
                entries.entry(Arc::as_ptr(&owner.inner) as usize).or_insert((owner,stream));
            }
        }
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            // Every independent original owner is joined even after a sibling
            // failed; a failed numerical stream capture authorizes no close.
            for (owner,stream) in entries.into_values() {
                let streams=device(&owner.inner.bundle.device).map_err(Failure::from)?.zip(stream).into_iter().collect();
                if let Err(error)=owner.retire_from_resources_owned(&streams).await {failures.push(Failure::from(error));}
            }
            Failure::combine("native workspace cleanup failed",failures,true)
        },|(),py|Ok(py.None()),Failure::into_python,||Ok(()))
    }
    /// One owned parent transaction: original allocation admission -> native
    /// pack -> exact control replies -> native readback. No Python resource
    /// continuation or independent keyed gate can release an arena early.
    #[pyo3(signature=(values,output_spec,parameters,event_loop,port,rpc=None,group=None,participants=None,tp_size=1))]
    fn forward_async(&self,py:Python<'_>,values:Py<PyAny>,output_spec:&Bound<'_,PyAny>,parameters:&Bound<'_,PyAny>,event_loop:Py<PyAny>,
        port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        rpc:Option<&omni_native_runtime::bindings::adapters::zmq_rpc::NativeZmqRpc>,
        group:Option<&omni_native_runtime::bindings::adapters::subprocess::NativeComputeGroup>,
        participants:Option<Vec<u64>>,tp_size:usize)->PyResult<Py<PyAny>> {
        self.check().map_err(error)?;
        let output:TensorSpec=serde_json::from_value(crate::value::capture(output_spec)?).map_err(|e|PyValueError::new_err(e.to_string()))?;
        output.byte_len().map_err(error)?;
        let parameters=crate::value::capture(parameters)?.as_object().cloned().ok_or_else(||PyValueError::new_err("forward parameters must be a plain object"))?;
        let control=ParentTransport::capture(rpc,group,participants,tp_size)?;
        let sources=capture(py,values.bind(py),None,"cpu",self.streams.as_ref())
            .map_err(|error|numerical_failure(py,error));
        let workspace=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            let owners=workspace.original_owners();let mut states=Vec::new();
            // All original allocations use one deterministic lock order, also
            // for overlapping composites. Closing uses these exact same locks.
            for owner in &owners {let state=owner.inner.state.lock_async().await;state.check().map_err(Failure::from)?;states.push(state);}
            let projection=workspace.clone();let executor=workspace.executor.clone();
            let mut sources=match sources {Ok(value)=>value,Err(error)=>{if unconfirmed(&error){for state in &mut states {state.failure=Some(error.clone());}}return Err(error);}};
            workspace.validate_capture(&sources,Some(&output)).map_err(Failure::from)?;
            let capture=match numerical(&executor,move|py| {
                sources.output=capture(py,py.None().bind(py),Some(output),&projection.devices[projection.output_rank],projection.streams.as_ref())?.output;Ok(sources)
            }).await {
                Ok(value)=>value,Err(error)=>{if unconfirmed(&error){for state in &mut states {state.failure=Some(error.clone());}}return Err(error);}
            };
            let projection=workspace.clone();let capture=Arc::new(capture);let source=capture.clone();
            let mut packed=match numerical(&executor,move|py|projection.plan(py,&source)).await {
                Ok(value)=>value,Err(error)=>{if unconfirmed(&error){for state in &mut states {state.failure=Some(error.clone());}}return Err(error);}
            };
            let mut parameters=parameters;
            parameters.insert("packed_inputs".into(),packed.inputs);parameters.insert("output_meta".into(),packed.output);
            let caps=workspace.caps().map_err(Failure::from)?;
            parameters.insert("native_kv_workspaces".into(),Value::Array(if workspace.arenas.len()==1 {
                caps.into_iter().map(|mut row|row.remove(0)).collect()
            }else{caps.into_iter().map(Value::Array).collect()}));
            parameters.insert("declared_layouts".into(),workspace.layouts.clone());parameters.insert("declared_slot_bindings".into(),workspace.slots.clone());
            // Full pure wire/schema validation before any copy side effect.
            omni_flow_llm_engine::control::encode_request("external_forward",parameters.clone(),false).map_err(Failure::from)?;
            for (owner,transfer) in packed.transfers.drain(..) {
                let index=owners.iter().position(|o|Arc::ptr_eq(&o.inner,&owner.inner)).unwrap();states[index].transfers.push(transfer);
            }
            let failed = run_all_state_transfers(&mut states, "parent workspace pack failed").await;
            // Drop only physically confirmed (including never-submitted)
            // captures. Unknown payloads remain on their original allocation.
            for state in &mut states {state.transfers.retain(|transfer|!transfer.physical_confirmed());}
            if let Some(failure)=failed {return Err(failure);}
            if let Err(error)=control.command("external_forward",parameters).await {
                // Only the original control protocol's decoded all-worker
                // failure is settled. Invalid/lost physical replies are sticky
                // Unknown on every original arena, never a successful close.
                let unknown=!matches!(error,DataFlowError::OperationFailed(_));let failure=Failure::from(error);
                if unknown {for state in &mut states {state.failure=Some(failure.clone());}}return Err(failure);
            }
            let projection=workspace.clone();let source=capture.clone();
            let restore=match numerical(&executor,move|py|projection.restore(py,source.output.as_ref().unwrap())).await {
                Ok(value)=>value,Err(error)=>{if unconfirmed(&error){for state in &mut states {state.failure=Some(error.clone());}}return Err(error);}
            };
            for (owner,transfer) in restore {
                let index=owners.iter().position(|o|Arc::ptr_eq(&o.inner,&owner.inner)).unwrap();states[index].transfers.push(transfer);
            }
            let failed = run_all_state_transfers(&mut states, "parent workspace readback failed").await;
            // Drop only physically confirmed (including never-submitted)
            // captures. Unknown payloads remain on their original allocation.
            for state in &mut states {state.transfers.retain(|transfer|!transfer.physical_confirmed());}
            if let Some(failure)=failed {return Err(failure);}
            // The returned independent Tensor is visible only after its real
            // DMA fence; dropping/cancelling the Python observer does not cancel
            // this accepted native transaction.
            numerical(&executor,move|py|Ok(capture.output.as_ref().unwrap().tensor.clone_ref(py))).await
        },|tensor,_|Ok(tensor),Failure::into_python,||Ok(()))
    }
}

impl NativeForwardWorkspace {
    async fn worker_control(&self,control:ParentTransport,
        kv:Value,release:bool,actual:Vec<Option<u64>>)->std::result::Result<(),Failure> {
        self.check().map_err(Failure::from)?;
        let owners=self.original_owners();let mut states=Vec::new();
        for owner in &owners {
            let state=owner.inner.state.lock_async().await;
            if state.failure.is_some(){return Err(Failure::from(DataFlowError::Quarantined("workspace transaction remains unknown".into())));}
            states.push(state);
        }
        if states.iter().all(|state|state.closed) {
            return if release {Ok(())}else{Err(Failure::from(invalid("cannot prepare a retired workspace")))};
        }
        let remote_done=states.iter().all(|state|state.closed||state.remote_released);
        if states.iter().any(|state|state.closed||state.retiring) && !(release&&remote_done) {
            return Err(Failure::from(DataFlowError::Quarantined("workspace partially retired without its original remote fence".into())));
        }
        if actual.len()!=owners.len(){return Err(Failure::from(invalid("workspace retirement stream coverage")));}
        for (owner,stream) in owners.iter().zip(&actual){owner.validate_retirement_stream(*stream).map_err(Failure::from)?;}
        let mut parameters=Map::from_iter([("capabilities_by_consumer".into(),serde_json::to_value(self.caps().map_err(Failure::from)?).map_err(Failure::from)?)]);
        if !release {
            parameters.insert("native_kv_capabilities".into(),kv);
            parameters.insert("forward_layouts".into(),self.layouts.clone());
            parameters.insert("native_kv_slot_bindings".into(),self.slots.clone());
        } else if !kv.is_null() {
            parameters.insert("kv_capabilities".into(),kv);
        }
        if !release {
            let binding=Arc::new(WorkspaceRelease{workspace:self.clone(),transport:control.clone()});
            for state in &mut states {state.release=Some(binding.clone());}
        }
        let response=if release&&remote_done {Ok(())}
            else if release {control.command("external_workspace_release",parameters).await}
            else{control.prepare(parameters).await};
        let retire=release&&response.is_ok() || !release&&matches!(&response,Err(DataFlowError::OperationFailed(_)));
        if retire {
            // Store the actual all-peer release/rollback proof BEFORE any
            // sibling parent close can fail. Retry joins only local unfinished
            // owners and never replays a completed remote release.
            for state in &mut states {state.remote_released=true;}
            let mut failures=Vec::new();
            for ((owner,state),stream) in owners.iter().zip(states.iter_mut()).zip(actual) {
                if let Err(error)=owner.retire_state_owned(state,stream).await {failures.push(Failure::from(error));}
            }
            let retired=states.iter().all(|state|state.closed);
            let detached=if retired {states.iter_mut().filter_map(|state|state.release.take()).collect::<Vec<_>>()}else{Vec::new()};
            drop(detached);
            if let Err(cleanup)=Failure::combine("workspace parent retirement failed",failures,true) {
                return Err(match response {Err(primary)=>Failure::Group("workspace preparation and retirement failed",vec![Failure::from(primary),cleanup]),Ok(())=>cleanup});
            }
        }
        match response {
            Ok(())=>Ok(()),
            Err(error)=>{
                let unconfirmed=!matches!(error,DataFlowError::OperationFailed(_));let error=Failure::from(error);
                if unconfirmed {for state in &mut states {state.failure=Some(error.clone());}}
                Err(error)
            },
        }
    }
}
fn owners_streams(workspace:&NativeForwardWorkspace)->PyResult<Vec<Option<u64>>> {
    workspace.original_owners().iter().map(|owner|stream(workspace.streams.as_ref(),device(&owner.inner.bundle.device).map_err(error)?)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn wire(value:Value)->Vec<u8> {serde_json::to_vec(&value).unwrap()}
    #[test]
    fn resident_business_failure_is_not_a_successful_physical_reply() {
        let replies=vec![wire(json!({"version":1,"completed":true})),
            wire(json!({"version":1,"completed":true,"success":false,"message":"actual model rejected"}))];
        assert!(matches!(confirm_resident_replies(&replies),Err(DataFlowError::OperationFailed(message)) if message=="actual model rejected"));
    }
    #[test]
    fn every_rank_is_decoded_before_a_settled_failure_is_selected() {
        let failed=wire(json!({"version":1,"completed":true,"success":false,"message":"settled"}));
        for unknown in [b"malformed".to_vec(),wire(json!({"version":1,"completed":false})),
            wire(json!({"version":1,"completed":true,"unconfirmed":true})),
            wire(json!({"version":1,"completed":true,"success":false})),
            wire(json!({"version":1,"completed":true,"success":"true"}))] {
            for replies in [vec![failed.clone(),unknown.clone()],vec![unknown,failed.clone()]] {
                assert!(matches!(confirm_resident_replies(&replies),Err(DataFlowError::Quarantined(_))));
            }
        }
    }
    #[test]
    fn empty_or_invalid_physical_envelopes_never_authorize_release() {
        assert!(matches!(confirm_resident_replies(&[]),Err(DataFlowError::Quarantined(_))));
        assert!(confirm_resident_replies(&[wire(json!({"version":1,"completed":true,"success":true}))]).is_ok());
        assert!(matches!(confirm_resident_replies(&[wire(json!({"version":2,"completed":true}))]),Err(DataFlowError::Quarantined(_))));
    }
}
