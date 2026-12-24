//! Capture Python values once; advance every publication through native futures.
use super::*;
use pyo3::types::{PyDict,PyList,PyTuple,PyBool,PyInt,PyFloat,PyString};
use omni_flow_data_flow_v2::{sdk::input,memory::{TensorReadPlan,ExternalTensorRead}};

pub(super) enum Item {
    Ready(Py<PyAny>),
    Rebound {value:Py<PyAny>,source:Value},
    Wire(Value),
    Tensor {spec:TensorSpec,dtype:String,device:String,address:u64,stream:Option<u64>,
        binding:Option<(u64,String,u64,usize)>,completed:bool,owner:Arc<Py<PyAny>>,stream_owner:Arc<Py<PyAny>>,
        replica:Option<(String,usize)>},
}
pub(super) struct Batch(pub Vec<(String,Vec<Item>)>);
pub(super) struct Completed {fields:Result<Vec<(String,Vec<Finished>)>>, _owners:Vec<Arc<Py<PyAny>>>}
pub(super) enum Finished {
    Ready(Py<PyAny>),
    Rebound {value:Py<PyAny>,source:Value},
    Wire(Value),
    Tensor {shape:Vec<usize>,dtype:String,device:String,value:Value,source:Value,replica:Option<(String,usize)>},
}
fn allocation(py:Python<'_>,shape:Vec<usize>,dtype:&str,device:&str,value:Py<PyAny>,source:Py<PyAny>,tensor:bool,replica:Option<(String,usize)>)->PyResult<Py<PyAny>> {
    let kwargs=PyDict::new(py);kwargs.set_item("value",value)?;kwargs.set_item("source",source)?;kwargs.set_item("is_tensor",tensor)?;
    if let Some((group,index))=replica {kwargs.set_item("replica_group",group)?;kwargs.set_item("replica_index",index)?;}
    Ok(py.import("omni_flow.data_flow.client.types")?.getattr("AllocationInfo")?.call((shape,dtype,device),Some(&kwargs))?.unbind())
}
fn to_py(py:Python<'_>,value:&Value)->PyResult<Py<PyAny>> {
    Ok(match value {
        Value::Null=>py.None(),Value::Bool(v)=>v.into_pyobject(py)?.to_owned().into_any().unbind(),
        Value::String(v)=>v.into_pyobject(py)?.into_any().unbind(),
        Value::Number(v)=>if let Some(v)=v.as_i64(){v.into_pyobject(py)?.into_any().unbind()}
            else if let Some(v)=v.as_u64(){v.into_pyobject(py)?.into_any().unbind()}
            else {v.as_f64().unwrap().into_pyobject(py)?.into_any().unbind()},
        Value::Array(v)=>PyList::new(py,v.iter().map(|v|to_py(py,v)).collect::<PyResult<Vec<_>>>()?)?.into_any().unbind(),
        Value::Object(v)=>{let result=PyDict::new(py);for(k,v)in v {result.set_item(k,to_py(py,v)?)?;}result.into_any().unbind()},
    })
}
impl Batch {
    pub(super) fn capture(py:Python<'_>,values:&Bound<'_,PyDict>)->PyResult<Self> {
        Self::capture_mode(py,values,false)
    }
    fn capture_mode(py:Python<'_>,values:&Bound<'_,PyDict>,wire:bool)->PyResult<Self> {
        let types=py.import("omni_flow.data_flow.client.types")?;let alloc=types.getattr("AllocationInfo")?;
        let replicas=types.getattr("TensorReplicaSet")?;let torch=py.import("torch")?;let tensor= torch.getattr("Tensor")?;
        let mapping=py.import("collections.abc")?.getattr("Mapping")?;
        let mut fields=Vec::with_capacity(values.len());
        for(name,value)in values.iter() {
            let name:String=name.extract()?;
            let group=if value.is_instance(&replicas)? {Some(value.getattr("group_id")?.extract::<String>()?)}else{None};
            let values=if group.is_some(){value.getattr("replicas")?.try_iter()?.collect::<PyResult<Vec<_>>>()?}else{vec![value]};
            let mut items=Vec::with_capacity(values.len());let mut signature=None;
            for(index,value)in values.into_iter().enumerate() {
                if value.is_instance(&alloc)? {
                    if group.is_some(){return Err(PyValueError::new_err("tensor replicas require tensors"));}
                    items.push(Item::Ready(value.unbind()));continue;
                }
                // Already wrapped lists preserve AllocationInfo identities.
                if group.is_none() && value.is_instance_of::<PyList>() && value.len()?>0 {
                    let entries=value.try_iter()?.collect::<PyResult<Vec<_>>>()?;
                    if entries.iter().all(|v|v.is_instance(&alloc).unwrap_or(false)) {
                        items.extend(entries.into_iter().map(|v|Item::Ready(v.unbind())));continue;
                    }
                }
                if value.is_instance(&tensor)? {
                    let shape=value.getattr("shape")?.extract::<Vec<usize>>()?;
                    let dtype=value.getattr("dtype")?.str()?.to_str()?.to_owned();
                    if group.is_some() {let current=(shape.clone(),dtype.clone());
                        if signature.as_ref().is_some_and(|s|s!=&current){return Err(PyValueError::new_err("equivalent replicas require identical shape/dtype"));}signature=Some(current);}
                    let device_obj=value.getattr("device")?;let device=device_obj.str()?.to_str()?.to_owned();
                    let (stream_owner, stream) = if device.starts_with("cuda") {
                        let owner = torch.getattr("cuda")?.call_method1("current_stream", (&device_obj,))?.unbind();
                        let handle: u64 = owner.bind(py).getattr("cuda_stream")?.extract()?;
                        (owner, Some(handle))
                    } else if device.starts_with("npu") {
                        let owner = torch.getattr("npu")?.call_method1("current_stream", (&device_obj,))?.unbind();
                        let bound = owner.bind(py);
                        let handle: u64 = bound
                            .getattr("npu_stream")
                            .or_else(|_| bound.getattr("cuda_stream"))?
                            .extract()?;
                        (owner, Some(handle))
                    } else {
                        (py.None(), None)
                    };
                    let spec=TensorSpec {dtype:input::dtype(&dtype).map_err(error)?,shape,strides:value.call_method0("stride")?.extract()?,offset:0};
                    let binding=match value.getattr("__data_flow_v2_output_binding__") {
                        Ok(value)=>Some(value.extract()?),
                        Err(e) if e.is_instance_of::<pyo3::exceptions::PyAttributeError>(py)=>None,
                        Err(e)=>return Err(e),
                    };
                    items.push(Item::Tensor {spec,dtype,device,address:value.call_method0("data_ptr")?.extract()?,stream,binding,completed:value.getattr("__data_flow_v2_completed_output__").and_then(|v|v.extract::<bool>()).unwrap_or(false),
                        owner:Arc::new(value.unbind()),stream_owner:Arc::new(stream_owner),replica:group.clone().map(|g|(g,index))});
                } else {
                    if group.is_some(){return Err(PyValueError::new_err("tensor replicas require tensors"));}
                    let sequence=value.is_instance_of::<PyList>()||value.is_instance_of::<PyTuple>();
                    let entries=if sequence {value.try_iter()?.collect::<PyResult<Vec<_>>>()?}else{vec![]};
                    let numeric=sequence&&entries.iter().all(|v|v.is_exact_instance_of::<PyBool>()||v.is_exact_instance_of::<PyInt>()||v.is_exact_instance_of::<PyFloat>());
                    let dtype=if value.is_none(){"None"}else if value.is_instance_of::<PyString>(){"str"}else if numeric {
                        if entries.iter().all(|v|v.is_exact_instance_of::<PyBool>()){"torch.bool"}
                        else if entries.iter().any(|v|v.is_exact_instance_of::<PyFloat>()){"torch.float32"}
                        else if entries.iter().all(|v|v.extract::<i64>().is_ok()){"torch.int64"}
                        else if entries.iter().all(|v|v.extract::<u64>().is_ok()){"torch.uint64"}
                        else{return Err(PyValueError::new_err("integer vector exceeds a lossless 64-bit tensor range"));}
                    }else if sequence||value.is_instance(&mapping)?||value.is_instance_of::<PyInt>()||value.is_instance_of::<PyFloat>() {"json"}
                    else{return Err(PyValueError::new_err("unsupported graph value"));};
                    let shape=if numeric{vec![entries.len()]}else{vec![]};
                    let value=if value.is_instance_of::<PyTuple>(){PyList::new(py,entries)?.into_any().unbind()}
                        else if value.is_instance(&mapping)?{py.import("builtins")?.getattr("dict")?.call1((value,))?.unbind()}else{value.unbind()};
                    if wire {
                        items.push(Item::Wire(json!({"shape":shape,"dtype":dtype,"device":"cpu",
                            "value":json_value(value.bind(py))?,"source":null,"is_tensor":numeric,
                            "replica_group":null,"replica_index":null})));
                    } else {
                        items.push(Item::Ready(allocation(py,shape,dtype,"cpu",value,py.None(),numeric,None)?));
                    }
                }
            }
            fields.push((name,items));
        }
        Ok(Self(fields))
    }
    pub(super) async fn finish(self,resources:NativeResources)->Result<Completed> {
        // Keep tensor owners through the existing completion converter. Their
        // final decrefs then happen under that GIL entry, before cleanup can run.
        let owners=self.0.iter().flat_map(|(_,items)|items).flat_map(|item|match item {
            Item::Ready(_)|Item::Rebound {..}|Item::Wire(_)=>vec![],
            Item::Tensor {owner,stream_owner,..}=>vec![owner.clone(),stream_owner.clone()],
        }).collect();
        let layout=self.0.iter().map(|(name,items)|(name.clone(),items.len())).collect::<Vec<_>>();
        let flat:Vec<Item>=self.0.into_iter().flat_map(|(_,items)|items).collect();
        let total=flat.len();
        // Coalesce bound tmp views that share (request, stream) into one batched
        // publish_tmp_views_owned RPC instead of N serial per-slice RPCs.
        let mut bound_groups=std::collections::BTreeMap::<(u64,Option<u64>),Vec<(usize,String,TensorSpec,String,String,Option<(String,usize)>)>>::new();
        let mut other_items=Vec::new();
        let mut offset_error:Option<DataFlowError>=None;
        for (index,item) in flat.into_iter().enumerate() {
            match item {
                Item::Tensor {mut spec,dtype,device,address,stream,binding:Some((request,name,base,offset)),completed:false,replica,..}=>{
                    match address.checked_sub(base)
                        .and_then(|delta|usize::try_from(delta).ok())
                        .and_then(|delta|offset.checked_add(delta))
                    {
                        Some(final_offset)=>{
                            spec.offset=final_offset;
                            bound_groups.entry((request,stream)).or_default().push((index,name,spec,dtype,device,replica));
                        },
                        None=>{
                            if offset_error.is_none() {
                                offset_error=Some(invalid(if address<base {"output view precedes native allocation"}else{"output offset overflow"}));
                            }
                        }
                    }
                },
                other=>other_items.push((index,other)),
            }
        }
        let fields:Result<Vec<(String,Vec<Finished>)>>=if let Some(error)=offset_error {
            Err(error)
        } else {
            let bound_futs=bound_groups.into_iter().map(|((request,stream),group)|{
                let resources=resources.clone();
                async move {
                    let mut out=Vec::with_capacity(group.len());
                    for chunk in group.chunks(256) {
                        let views:Vec<(String,TensorSpec)>=chunk.iter().map(|(_,name,spec,_,_,_)|(name.clone(),spec.clone())).collect();
                        let sources=resources.publish_tmp_views_owned(request,views,stream).await?;
                        if sources.len()!=chunk.len() {return Err(invalid("missing output source"));}
                        for ((index,_,spec,dtype,device,replica),source) in chunk.iter().zip(sources) {
                            out.push((*index,Finished::Tensor {
                                shape:spec.shape.clone(),dtype:dtype.clone(),device:device.clone(),
                                value:Value::Null,source,replica:replica.clone(),
                            }));
                        }
                    }
                    Ok::<_,DataFlowError>(out)
                }
            });
            let other_futs=other_items.into_iter().map(|(index,item)|{
                let resources=resources.clone();
                async move {
                    let finished=match item {
                        Item::Ready(value)=>Finished::Ready(value),
                        Item::Rebound {value,source}=>Finished::Rebound {value,source},
                        Item::Wire(value)=>Finished::Wire(value),
                        Item::Tensor {spec,dtype,device,address,stream,completed,owner,stream_owner,replica,..}=>{
                            let source=if completed {
                                Some(serde_json::from_str(&resources.export_completed_output_owned(address,spec.clone(),&device,stream).await?)?)
                            }else{resources.export_output_owned(address,spec.clone(),&device,stream).await?.map(|s|serde_json::from_str(&s)).transpose()?};
                            let value=if source.is_none(){
                                if spec.byte_len()?>4096{return Err(invalid("tensor is not an MM output; allocate it with create_output"));}
                                let plan=unsafe{TensorReadPlan::new(address,spec.clone())}?;
                                let mut reader=unsafe{ExternalTensorRead::new(plan,super::device(&device)?.map(|d|(d,stream.unwrap_or(0))))}?;
                                let bytes=unsafe{reader.read().await};
                                if !reader.physical_joined(){std::mem::forget(owner.clone());std::mem::forget(stream_owner.clone());}
                                omni_flow_data_flow_v2::sdk::output::tensor_json(&spec,&bytes?)?
                            }else{Value::Null};
                            Finished::Tensor {shape:spec.shape,dtype,device,value,source:source.unwrap_or(Value::Null),replica}
                        }
                    };
                    Ok::<_,DataFlowError>((index,finished))
                }
            });
            let bound_replies=omni_native_runtime::task::collect_bounded(bound_futs,std::num::NonZeroUsize::new(16).unwrap()).await;
            let other_replies=omni_native_runtime::task::collect_bounded(other_futs,std::num::NonZeroUsize::new(16).unwrap()).await;
            let mut ordered:Vec<Option<Finished>>=(0..total).map(|_|None).collect();
            let mut first_error=None;
            for reply in bound_replies {
                match reply {
                    Ok(items)=>{for (index,finished) in items {ordered[index]=Some(finished);}},
                    Err(error)=>{if first_error.is_none(){first_error=Some(error);}},
                }
            }
            for reply in other_replies {
                match reply {
                    Ok((index,finished))=>{ordered[index]=Some(finished);},
                    Err(error)=>{if first_error.is_none(){first_error=Some(error);}},
                }
            }
            match first_error {
                Some(error)=>Err(error),
                None=>{
                    let mut replies=ordered.into_iter().map(|item|item.ok_or_else(||invalid("missing wrapped output"))).collect::<Result<Vec<_>>>()?.into_iter();
                    Ok(layout.into_iter().map(|(name,count)|(name,replies.by_ref().take(count).collect())).collect())
                }
            }
        };
        Ok(Completed {fields,_owners:owners})
    }
}
pub(super) fn into_python(py:Python<'_>,completed:Completed) -> PyResult<Py<PyAny>> {
    let fields=completed.fields.map_err(error)?;
    let result=PyDict::new(py);
    for(name,items)in fields {
        let items=items.into_iter().map(|item|match item {
            Finished::Ready(value)=>Ok(value),
            Finished::Rebound {value,source}=>{
                let kwargs=PyDict::new(py);kwargs.set_item("source",to_py(py,&source)?)?;
                Ok(py.import("dataclasses")?.getattr("replace")?.call((value,),Some(&kwargs))?.unbind())
            },
            Finished::Wire(_)=>Err(PyValueError::new_err("wire output cannot become a local allocation")),
            Finished::Tensor {shape,dtype,device,value,source,replica}=>allocation(py,shape,&dtype,&device,to_py(py,&value)?,to_py(py,&source)?,true,replica),
        }).collect::<PyResult<Vec<_>>>()?;
        result.set_item(name,PyList::new(py,items)?)?;
    }
    Ok(result.into_any().unbind())
}

// One-shot publication service. Only the retained versioned C ABI crosses
// cdylibs; Tensor owners and all resource authority stay in the provider.
pub(super) struct Publication {
    batch: std::sync::Mutex<Option<Batch>>,
    resources: NativeResources,
}
fn json_value(value:&Bound<'_,PyAny>)->PyResult<Value> {json_value_at(value,0)}
fn json_value_at(value:&Bound<'_,PyAny>,depth:usize)->PyResult<Value> {
    if depth>=256 {return Err(PyValueError::new_err("cyclic or excessively nested graph value"));}
    if value.is_none(){return Ok(Value::Null)}
    if value.is_instance_of::<PyBool>(){return Ok(Value::Bool(value.extract()?))}
    if value.is_instance_of::<PyString>(){return Ok(Value::String(value.extract()?))}
    if value.is_instance_of::<PyInt>() {
        if let Ok(v)=value.extract::<i64>() {return Ok(Value::from(v));}
        if let Ok(v)=value.extract::<u64>() {return Ok(Value::from(v));}
        let text=value.py().get_type::<PyInt>().getattr("__repr__")?.call1((value,))?;
        return text.extract::<String>()?.parse::<serde_json::Number>().map(Value::Number)
            .map_err(|e|PyValueError::new_err(e.to_string()));
    }
    if value.is_instance_of::<PyFloat>() {
        return serde_json::Number::from_f64(value.extract()?).map(Value::Number)
            .ok_or_else(||PyValueError::new_err("nonfinite graph number"));
    }
    if let Ok(value)=value.downcast::<PyDict>() {
        return value.iter().map(|(k,v)| {
            let key=if k.is_instance_of::<PyString>() {k.extract()?}
                else if k.is_none(){"null".into()}
                else if k.is_instance_of::<PyBool>() {if k.extract::<bool>()? {"true".into()}else{"false".into()}}
                else if k.is_instance_of::<PyInt>()||k.is_instance_of::<PyFloat>() {k.str()?.to_str()?.to_owned()}
                else {return Err(PyValueError::new_err("JSON object keys must be scalar"));};
            Ok((key,json_value_at(&v,depth+1)?))
        }).collect::<PyResult<serde_json::Map<_,_>>>().map(Value::Object);
    }
    if value.is_instance_of::<PyList>()||value.is_instance_of::<PyTuple>() {
        return value.try_iter()?.map(|v|json_value_at(&v?,depth+1)).collect::<PyResult<Vec<_>>>().map(Value::Array);
    }
    Err(PyValueError::new_err("graph allocation must contain JSON values or a physical source"))
}
fn wire_ready_allocation(py:Python<'_>,value:&Py<PyAny>,tensor:&Bound<'_,PyAny>)->PyResult<Value> {
    let bound=value.bind(py);
    let mut fields=serde_json::Map::new();
    for name in ["shape","dtype","device","source","value","is_tensor","replica_group","replica_index"] {
        let attr=bound.getattr(name)?;
        let serialized=if name=="value" && attr.is_instance(tensor)? {
            let host=if attr.getattr("device")?.str()?.to_str()?.starts_with("cpu") {
                attr
            } else {
                attr.call_method0("cpu")?
            };
            json_value(&host.call_method0("tolist")?)?
        } else {
            json_value(&attr)?
        };
        fields.insert(name.into(),serialized);
    }
    if !fields["source"].is_null() && fields["is_tensor"]!=Value::Bool(true) {
        return Err(PyValueError::new_err("inline controls cannot carry physical tensor authority"));
    }
    Ok(Value::Object(fields))
}
impl Publication {
    pub(super) fn capture(py:Python<'_>,values:&Bound<'_,PyDict>,resources:NativeResources)->PyResult<Self> {
        let mut batch=Batch::capture_mode(py,values,true)?;
        let tensor=py.import("torch")?.getattr("Tensor")?;
        for (_,items) in &mut batch.0 {for item in items {
            if let Item::Ready(value)=item {
                *item=Item::Wire(wire_ready_allocation(py,value,&tensor)?);
            }
        }}
        Ok(Self {batch:std::sync::Mutex::new(Some(batch)),resources})
    }
}
impl omni_native_runtime::service_abi::Service for Publication {
    // The retained numerical owners are still destroyed through Python here.
    // A Rust service table cannot hide this runtime boundary from strict ingress.
    fn execution_contract(&self)->omni_native_runtime::service_abi::ExecutionContract {omni_native_runtime::service_abi::ExecutionContract::PYTHON_RUNTIME}
    fn call(&self,request:Vec<u8>)->omni_native_runtime::service_abi::ServiceFuture {
        let batch=self.batch.lock().unwrap().take();let resources=self.resources.clone();
        Box::pin(async move {
            let result=async {
                if request!=b"omni.graph-output/v1" {return Err(invalid("unsupported output publication protocol"));}
                let batch=batch.ok_or_else(||invalid("output publication already consumed"))?;
                let completed=batch.finish(resources).await?;
                let Completed {fields,_owners}=completed;
                let result=fields.and_then(|fields|fields.into_iter().map(|(name,items)| {
                    let values=items.into_iter().map(|item| {
                        let value=match item {
                            Finished::Wire(value)=>value,
                            Finished::Tensor {shape,dtype,device,value,source,replica}=>{
                                let (group,index)=replica.map(|(g,i)|(Some(g),Some(i))).unwrap_or_default();
                                json!({"shape":shape,"dtype":dtype,"device":device,"value":value,
                                    "source":source,"is_tensor":true,"replica_group":group,"replica_index":index})
                            },
                            Finished::Ready(_)|Finished::Rebound {..}=>return Err(invalid("uncaptured graph allocation")),
                        };
                        Ok(json!({"__omni_transport_adapter_v1__":"omni.tensor-meta/v1","value":value}))
                    }).collect::<Result<Vec<_>>>()?;
                    Ok((name,Value::Array(values)))
                }).collect::<Result<serde_json::Map<_,_>>>());
                // Final Python owner release is joined before the consumer can
                // ACK the output or finish its resource cleanup.
                if !_owners.is_empty() {omni_native_runtime::bindings::python::with_python(|_|drop(_owners));}
                result
            }.await;
            serde_json::to_vec(&match result {
                Ok(fields)=>json!({"status":"ok","fields":fields}),
                Err(error)=>json!({"status":"error","message":error.to_string()}),
            }).expect("publication response")
        })
    }
}

pub(super) struct Groups {batch:Batch,layout:Vec<(Py<PyAny>,Vec<(String,String)>)>}
impl Groups {
    pub(super) fn capture(py:Python<'_>,groups:&Bound<'_,PyDict>)->PyResult<Self> {
        Self::capture_mode(py,groups,false)
    }
    fn capture_mode(py:Python<'_>,groups:&Bound<'_,PyDict>,wire:bool)->PyResult<Self> {
        let mut fields=vec![];let mut layout=vec![];
        for (key,frame) in groups.iter() {
            let batch=Batch::capture_mode(py,frame.downcast::<PyDict>()?,wire)?;
            let mut names=vec![];
            for (name,items) in batch.0 {
                let slot=fields.len().to_string();names.push((name,slot.clone()));fields.push((slot,items));
            }
            layout.push((key.unbind(),names));
        }
        Ok(Self {batch:Batch(fields),layout})
    }
    pub(super) async fn finish(self,resources:NativeResources)->Result<CompletedGroups> {
        Ok(CompletedGroups {completed:self.batch.finish(resources).await?,layout:self.layout})
    }
}
pub(super) struct CompletedGroups {completed:Completed,layout:Vec<(Py<PyAny>,Vec<(String,String)>)>}
pub(super) fn groups_into_python(py:Python<'_>,groups:CompletedGroups)->PyResult<Py<PyAny>> {
    let fields=into_python(py,groups.completed)?;let fields=fields.bind(py).downcast::<PyDict>()?;
    let result=PyDict::new(py);
    for (key,names) in groups.layout {
        let frame=PyDict::new(py);
        for (name,slot) in names {frame.set_item(name,fields.get_item(slot)?.ok_or_else(||PyValueError::new_err("missing output batch field"))?)?;}
        result.set_item(key,frame)?;
    }
    Ok(result.into_any().unbind())
}

/// Capture once, then publish and transfer all member leases without Python
/// orchestration. The enclosing native batch owner remains the failure and
/// physical-drain authority; this operation never creates another lifecycle.
pub(super) struct Handoff {groups:Groups,request:u64,targets:std::collections::HashMap<String,u64>}
impl Handoff {
    pub(super) fn capture(py:Python<'_>,values:&Bound<'_,PyDict>,targets:&Bound<'_,PyDict>,
        request:u64,resources:&NativeResources)->PyResult<Self> {
        Self::capture_mode(py,values,targets,request,resources,false)
    }
    fn capture_mode(py:Python<'_>,values:&Bound<'_,PyDict>,targets:&Bound<'_,PyDict>,
        request:u64,resources:&NativeResources,wire:bool)->PyResult<Self> {
        let mut groups=Groups::capture_mode(py,values,wire)?;
        let owner=serde_json::to_value(resources.client.owner().map_err(error)?).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let mut slots=std::collections::HashMap::new();
        for (key,names) in &groups.layout {
            let target=targets.get_item(key)?.ok_or_else(||PyValueError::new_err("batch output has no member request"))?.extract::<u64>()?;
            for (_,slot) in names {slots.insert(slot.clone(),target);}
        }
        // Already wrapped values retain their original DTO and metadata.
        // Only batch-owned physical sources need a final source replacement.
        let tensor=py.import("torch")?.getattr("Tensor")?;
        for (_,items) in &mut groups.batch.0 {for item in items {
            if let Item::Ready(value)=item {
                let source=json_value(&value.bind(py).getattr("source")?)?;
                if wire {
                    *item=Item::Wire(wire_ready_allocation(py,value,&tensor)?);
                }else if source["owner"]==owner && source["request"].as_u64()==Some(request) {
                    *item=Item::Rebound {value:value.clone_ref(py),source};
                }
            }
        }}
        Ok(Self {groups,request,targets:slots})
    }
    pub(super) async fn finish(self,resources:NativeResources)->Result<CompletedGroups> {
        let mut groups=self.groups.finish(resources.clone()).await?;
        let owner=serde_json::to_value(resources.client.owner()?)?;
        let fields=match &mut groups.completed.fields {Ok(fields)=>fields,Err(_)=>return Ok(groups)};
        let mut aliases=std::collections::BTreeMap::new();
        let operation=resources.client.next_operation_id(self.request)?;
        for (slot,items) in fields.iter() {for item in items {
            let source=match item {Finished::Tensor {source,..}|Finished::Rebound {source,..}=>source,Finished::Wire(value)=>&value["source"],_=>continue};
            if source["owner"]!=owner || source["request"].as_u64()!=Some(self.request) {continue;}
            let name=source["name"].as_str().ok_or_else(||invalid("batch source name"))?;
            let key=(self.targets[slot],name.to_owned());
            let index=aliases.len();aliases.entry(key).or_insert_with(||format!("batch-view-{}-{operation}-{index}",self.request));
        }}
        if aliases.is_empty() {return Ok(groups);}
        let mut targets=std::collections::BTreeMap::<u64,Vec<(String,String)>>::new();
        for ((target,name),alias) in &aliases {targets.entry(*target).or_default().push((name.clone(),alias.clone()));}
        let transfer=targets.iter().map(|(request,names)|json!({"owner":owner,"request":request,"names":names})).collect::<Vec<_>>();
        let receipt_json=resources.transfer_outputs_owned(self.request,json!(transfer),false).await?;
        let receipt:Value=serde_json::from_str(&receipt_json)?;
        let bindings_arr=receipt["receipt"]["bindings"].as_array().ok_or_else(||invalid("batch transfer receipt missing bindings"))?;
        let expected_count:usize=targets.values().map(Vec::len).sum();
        if bindings_arr.len()!=expected_count {return Err(invalid("batch transfer receipt binding count mismatch"));}
        // transfer_tensors preserves the underlying allocation and TensorSpec
        // verbatim and returns the authoritative target TmpBinding in exact
        // target/name order. Avoid N extra describe_outputs_owned RPCs.
        let mut transferred_bindings=std::collections::HashMap::with_capacity(expected_count);
        let mut binding_iter=bindings_arr.iter();
        for (target_req,names) in &targets {
            for (_,alias) in names {
                let binding=binding_iter.next().ok_or_else(||invalid("missing transferred binding"))?.clone();
                transferred_bindings.insert((*target_req,alias.clone()),binding);
            }
        }
        for (slot,items) in fields {for item in items {
            let source=match item {Finished::Tensor {source,..}|Finished::Rebound {source,..}=>source,Finished::Wire(value)=>&mut value["source"],_=>continue};
            if source["owner"]!=owner || source["request"].as_u64()!=Some(self.request) {continue;}
            let target=self.targets[slot];
            let alias=&aliases[&(target,source["name"].as_str().ok_or_else(||invalid("batch source name"))?.to_owned())];
            let binding=&transferred_bindings[&(target,alias.clone())];
            source["request"]=json!(target);source["name"]=json!(alias);
            source["binding"]=binding.clone();
        }}
        Ok(groups)
    }
}

/// Numerical capture only: dispatch keys and AllocationInfo metadata become
/// native graph-output values once, before native publication/handoff awaits.
/// The original BatchBackend remains the sole admission/cancel/drain owner.
pub(super) struct GroupPublication {
    handoff:std::sync::Mutex<Option<Handoff>>,
    layout:Vec<(String,Vec<(String,String)>)>,
    resources:NativeResources,
    owners:std::sync::Mutex<Vec<Arc<Py<PyAny>>>>,
}
impl GroupPublication {
    pub(super) fn capture(py:Python<'_>,values:&Bound<'_,PyDict>,targets:&Bound<'_,PyDict>,
        request:u64,resources:NativeResources)->PyResult<Self> {
        let mut handoff=Handoff::capture_mode(py,values,targets,request,&resources,true)?;
        let layout=std::mem::take(&mut handoff.groups.layout).into_iter().map(|(key,names)|
            Ok((key.bind(py).extract::<String>()?,names))).collect::<PyResult<Vec<_>>>()?;
        // Retain an additional final-decref fence even when native handoff
        // fails after a sibling producer has already completed.
        let owners=handoff.groups.batch.0.iter().flat_map(|(_,items)|items).flat_map(|item|match item {
            Item::Tensor {owner,stream_owner,..}=>vec![owner.clone(),stream_owner.clone()],_=>vec![],
        }).collect();
        Ok(Self {handoff:std::sync::Mutex::new(Some(handoff)),layout,resources,
            owners:std::sync::Mutex::new(owners)})
    }
}
fn native_fields(completed:Completed)->Result<serde_json::Map<String,Value>> {
    let Completed {fields,_owners}=completed;
    let result=fields.and_then(|fields|fields.into_iter().map(|(name,items)| {
        let values=items.into_iter().map(|item| {
            let value=match item {
                Finished::Wire(value)=>value,
                Finished::Tensor {shape,dtype,device,value,source,replica}=>{
                    let (group,index)=replica.map(|(g,i)|(Some(g),Some(i))).unwrap_or_default();
                    json!({"shape":shape,"dtype":dtype,"device":device,"value":value,"source":source,
                        "is_tensor":true,"replica_group":group,"replica_index":index})
                },
                Finished::Ready(_)|Finished::Rebound {..}=>return Err(invalid("uncaptured native group allocation")),
            };
            Ok(json!({"__omni_transport_adapter_v1__":"omni.tensor-meta/v1","value":value}))
        }).collect::<Result<Vec<_>>>()?;
        Ok((name,Value::Array(values)))
    }).collect());
    if !_owners.is_empty(){omni_native_runtime::bindings::python::with_python(|_|drop(_owners));}
    result
}
impl omni_native_runtime::service_abi::Service for GroupPublication {
    // The only Python work after capture is final Tensor/stream PyObject
    // destruction; there is no Python resource method or framework callback.
    fn execution_contract(&self)->omni_native_runtime::service_abi::ExecutionContract {
        omni_native_runtime::service_abi::ExecutionContract::PYTHON_RUNTIME
    }
    fn call(&self,request:Vec<u8>)->omni_native_runtime::service_abi::ServiceFuture {
        let handoff=self.handoff.lock().unwrap().take();let resources=self.resources.clone();
        let layout=self.layout.clone();let owners=std::mem::take(&mut *self.owners.lock().unwrap());
        Box::pin(async move {
            let result=async {
                if request!=omni_flow_data_flow_v2::sdk::graph_output::GROUP_OUTPUT_PROTOCOL {return Err(invalid("unsupported grouped output protocol"));}
                let handoff=handoff.ok_or_else(||invalid("grouped output publication already consumed"))?;
                let groups=handoff.finish(resources).await?;
                let mut fields=native_fields(groups.completed)?;
                let groups=layout.into_iter().map(|(dispatch,names)|{
                    let frame=names.into_iter().map(|(name,slot)|
                        fields.remove(&slot).map(|value|(name,value)).ok_or_else(||invalid("missing native group field")))
                        .collect::<Result<serde_json::Map<_,_>>>()?;
                    Ok((dispatch,Value::Object(frame)))
                }).collect::<Result<serde_json::Map<_,_>>>()?;
                Ok(groups)
            }.await;
            if !owners.is_empty(){omni_native_runtime::bindings::python::with_python(|_|drop(owners));}
            serde_json::to_vec(&match result {
                Ok(groups)=>omni_flow_data_flow_v2::sdk::graph_output::GroupOutputReply::Ok {groups},
                Err(error)=>omni_flow_data_flow_v2::sdk::graph_output::GroupOutputReply::Error {message:error.to_string()},
            }).expect("native group publication reply")
        })
    }
}
