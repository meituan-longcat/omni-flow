//! Default graph-to-model input orchestration on the original resource owner.
//! Python callbacks construct numerical tensor objects only, after native IO.
use super::*;
use pyo3::{types::{PyDict,PyList},exceptions::PyTypeError};
use omni_flow_data_flow_v2::sdk::input::{Replica,select_replicas};
use omni_native_runtime::bindings::business::PinnedWorker;

struct Field {key:Py<PyAny>,items:Vec<Item>}
struct ShardedProjection {
    target_device: String,
    total_rows: usize,
    shards: Vec<(usize, usize, usize, usize, String, usize)>,
}
enum Item {Value(Py<PyAny>),Inline(Py<PyAny>),Source(usize),ShardedSource(ShardedProjection)}
struct Captured {grouped:bool,groups:Vec<Vec<Field>>,sources:Vec<(Value,String)>}
struct Adapters {allocation:Py<PyAny>,view:Py<PyAny>,inline:Py<PyAny>,target:String,default_cuda:Option<u32>,failure_types:omni_native_runtime::bindings::errors::PhysicalFailureTypes}
#[pyclass]
pub(super) struct InputProjection {resources:NativeResources,adapters:Arc<Adapters>}
impl Adapters {
    fn fields(&self,py:Python<'_>,values:&Bound<'_,PyAny>,sources:&mut Vec<(Value,String)>)->PyResult<Vec<Field>> {
        let mut fields=Vec::new();
        for pair in values.call_method0("items")?.try_iter()? {
            let pair=pair?;let key=pair.get_item(0)?.unbind();let value=pair.get_item(1)?;
            let values=if let Ok(values)=value.downcast::<PyList>(){values.iter().collect::<Vec<_>>()}else{vec![value]};
            let selected=if values.first().is_some_and(|value|value.is_instance(self.allocation.bind(py)).unwrap_or(false)) {
                let replicas=values.iter().map(|value|Ok((value.getattr("device")?.extract::<String>()?,
                    value.getattr("replica_group")?.extract::<Option<String>>()?,
                    value.getattr("replica_index")?.extract::<Option<i64>>()?))).collect::<PyResult<Vec<_>>>()?;
                let replicas=replicas.iter().map(|(device,group,index)|Replica {device,group:group.as_deref(),index:*index}).collect::<Vec<_>>();
                select_replicas(&replicas,&self.target)
            }else{(0..values.len()).collect()};
            let mut items=Vec::new();
            for index in selected {
                let value=&values[index];
                if !value.is_instance(self.allocation.bind(py))? {items.push(Item::Value(value.clone().unbind()));continue;}
                let source=value.getattr("source")?;
                if !source.is_none() {
                    let source=crate::value::capture(&source)?;
                    // Only canonical string mapping occurs here: no callback,
                    // device discovery, IO, current-stream or CUDA work.
                    let device=value.getattr("device")?.extract::<String>()?;
                    let device=if device=="cuda" || device=="npu" {
                        format!("{device}:{}",self.default_cuda.ok_or_else(||PyValueError::new_err("ambiguous accelerator input has no startup-bound device"))?)
                    }else{device};
                    super::device(&device).map_err(error)?;
                    if let Some(sharded)=source.get("sharded_tmp") {
                        let total_rows=sharded["shape"].as_array().and_then(|s|s.first()).and_then(Value::as_u64).unwrap_or(0) as usize;
                        let raw_shards=sharded["shards"].as_array().ok_or_else(||PyValueError::new_err("sharded_tmp shards must be an array"))?;
                        let mut shard_entries=Vec::with_capacity(raw_shards.len());
                        for entry in raw_shards {
                            let shard_index=entry["shard_index"].as_u64().ok_or_else(||PyValueError::new_err("sharded_tmp shard_index"))? as usize;
                            let row_start=entry["row_start"].as_u64().ok_or_else(||PyValueError::new_err("sharded_tmp row_start"))? as usize;
                            let row_end=entry["row_end"].as_u64().ok_or_else(||PyValueError::new_err("sharded_tmp row_end"))? as usize;
                            let padded_rows=entry.get("padded_rows").and_then(Value::as_u64).map(|v|v as usize).unwrap_or(row_end.saturating_sub(row_start));
                            let shard_device=entry["device"].as_str().ok_or_else(||PyValueError::new_err("sharded_tmp device"))?.to_owned();
                            super::device(&shard_device).map_err(error)?;
                            let idx=sources.len();
                            sources.push((entry["source"].clone(),shard_device.clone()));
                            shard_entries.push((shard_index,row_start,row_end,padded_rows,shard_device,idx));
                        }
                        items.push(Item::ShardedSource(ShardedProjection {
                            target_device: device,
                            total_rows,
                            shards: shard_entries,
                        }));
                    } else {
                        items.push(Item::Source(sources.len()));sources.push((source,device));
                    }
                }else if value.getattr("is_tensor")?.is_truthy()? {items.push(Item::Inline(value.clone().unbind()));}
                else {items.push(Item::Value(value.getattr("value")?.unbind()));}
            }
            fields.push(Field {key,items});
        }
        Ok(fields)
    }
    fn capture(&self,py:Python<'_>,values:&Bound<'_,PyAny>,flatten:bool)->PyResult<Captured> {
        self.capture_depth(py,values,flatten,0)
    }
    fn capture_depth(&self,py:Python<'_>,values:&Bound<'_,PyAny>,flatten:bool,depth:usize)->PyResult<Captured> {
        if depth>128 {return Err(PyValueError::new_err("input group nesting exceeds 128"));}
        let mut sources=Vec::new();
        if let Ok(groups)=values.downcast::<PyList>() {
            if groups.len()==1 {return self.capture_depth(py,&groups.get_item(0)?,flatten,depth+1);}
            if !flatten {
                let groups=groups.iter().map(|group|self.fields(py,&group,&mut sources)).collect::<PyResult<Vec<_>>>()?;
                return Ok(Captured {grouped:true,groups,sources});
            }
            let merged=PyDict::new(py);
            for group in groups.iter() {
                for pair in group.call_method0("items")?.try_iter()? {
                    let pair=pair?;let key=pair.get_item(0)?;let value=pair.get_item(1)?;
                    let items=if let Some(items)=merged.get_item(&key)? {items.downcast_into::<PyList>()?}
                        else {let items=PyList::empty(py);merged.set_item(&key,&items)?;items};
                    if let Ok(values)=value.downcast::<PyList>() {for value in values.iter(){items.append(value)?;}}
                    else{items.append(value)?;}
                }
            }
            let fields=self.fields(py,merged.as_any(),&mut sources)?;
            return Ok(Captured {grouped:false,groups:vec![fields],sources});
        }
        let fields=self.fields(py,values,&mut sources)?;
        Ok(Captured {grouped:false,groups:vec![fields],sources})
    }
    fn project(&self,py:Python<'_>,captured:&Captured,handles:&[ResourceTensor])->PyResult<Py<PyAny>> {
        if handles.len()!=captured.sources.len(){return Err(PyRuntimeError::new_err("input view coverage changed"));}
        // Adapt all admitted views together. _input_views clears successfully
        // adapted siblings on failure; it performs no MM IO or coordination.
        let bindings=PyList::empty(py);
        for (source,device) in &captured.sources {
            bindings.append((py.None(),0,crate::value::project(py,source)?,device))?;
        }
        let handles=PyList::new(py,handles.iter().map(|value|Py::new(py,ResourceTensor {view:value.view.clone(),output_name:value.output_name.clone(),peer_capabilities:value.peer_capabilities.clone(),allocation_index:value.allocation_index})).collect::<PyResult<Vec<_>>>()?)?;
        let views=self.view.bind(py).call1((handles,bindings))?;
        let mut groups=Vec::new();
        for fields in &captured.groups {
            let group=PyDict::new(py);
            for field in fields {
                let mut items=Vec::new();
                for item in &field.items {
                    let value=match item {
                        Item::Value(value)=>value.clone_ref(py),
                        Item::Inline(value)=>self.inline.bind(py).call1((value,))?.unbind(),
                        Item::Source(index)=>views.get_item(*index)?.unbind(),
                        Item::ShardedSource(sharded)=>{
                            let sharded_mod=py.import("omni_flow.data_flow.client.sharded_tmp")?;
                            let shard_spec_cls=sharded_mod.getattr("ShardSpec")?;
                            let handle_cls=sharded_mod.getattr("ShardedTmpHandle")?;
                            let specs=PyList::empty(py);
                            let buffers=PyList::empty(py);
                            for (shard_index,row_start,row_end,padded_rows,shard_device,idx) in &sharded.shards {
                                let kwargs=pyo3::types::PyDict::new(py);
                                kwargs.set_item("shard_index",*shard_index)?;
                                kwargs.set_item("device",shard_device.as_str())?;
                                kwargs.set_item("row_start",*row_start)?;
                                kwargs.set_item("row_end",*row_end)?;
                                kwargs.set_item("padded_rows",*padded_rows)?;
                                kwargs.set_item("pad_rows",padded_rows.saturating_sub(row_end.saturating_sub(*row_start)))?;
                                specs.append(shard_spec_cls.call((),Some(&kwargs))?)?;
                                buffers.append(views.get_item(*idx)?)?;
                            }
                            let handle=handle_cls.call1((specs,buffers))?;
                            let kwargs=pyo3::types::PyDict::new(py);
                            kwargs.set_item("target_device",sharded.target_device.as_str())?;
                            handle.call_method("read_range",(0usize,sharded.total_rows),Some(&kwargs))?.unbind()
                        },
                    };
                    items.push(value);
                }
                let value=if items.len()==1 {items.pop().unwrap()}else{PyList::new(py,items)?.into_any().unbind()};
                group.set_item(field.key.bind(py),value)?;
            }
            groups.push(group.into_any().unbind());
        }
        if captured.grouped {Ok(PyList::new(py,groups)?.into_any().unbind())}
        else {groups.pop().ok_or_else(||PyRuntimeError::new_err("input group absent"))}
    }
}
/// The original projection operation retains its real input borrow owners
/// independently of the numerical worker transport. It is not a resource
/// index, allocator, scheduler or recoverable completion authority.
struct ProjectionCall {
    owners:Option<(Arc<Adapters>,Captured,Vec<ResourceTensor>)>,
    confirmed:AtomicBool,
}
impl Drop for ProjectionCall {
    fn drop(&mut self) {
        if let Some((adapters,captured,handles))=self.owners.take() {
            if self.confirmed.load(Ordering::Acquire) {
                for handle in &handles {handle.view.views.fetch_sub(1,Ordering::AcqRel);}
            }else{
                // An unwound worker closure cannot drop the last grant or
                // opaque numerical input owner before a real completion proof.
                std::mem::forget((adapters,captured,handles));
            }
        }
    }
}
#[pymethods]
impl InputProjection {
    #[pyo3(signature=(event_loop,port,values,flatten=false))]
    fn resolve_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        values:&Bound<'_,PyAny>,flatten:bool)->PyResult<Py<PyAny>> {
        let captured=self.adapters.capture(py,values,flatten)?;
        let resources=self.resources.clone();let adapters=self.adapters.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            // All owner/source validation and request/device grouping precede
            // acquiring the first view under the original native grant owner.
            let handles=input_views::resolve_captured(resources,captured.sources.clone()).await.map_err(error)?;
            for handle in &handles {handle.view.views.fetch_add(1,Ordering::AcqRel);}
            let call=Arc::new(ProjectionCall {owners:Some((adapters,captured,handles)),confirmed:AtomicBool::new(false)});
            let worker=match PinnedWorker::new() {Ok(worker)=>worker,Err(error)=>{call.confirmed.store(true,Ordering::Release);return Err(error)}};
            let numerical=call.clone();
            let accepted=match worker.call(move|py| {
                let (adapters,captured,handles)=numerical.owners.as_ref().unwrap();
                adapters.project(py,captured,handles)
            }) {Ok(accepted)=>accepted,Err(error)=>{call.confirmed.store(true,Ordering::Release);return Err(error)}};
            match accepted.await {
                Some(result)=>{
                    let confirmed=match &result {
                        Ok(_)=>true,
                        Err(error)=>omni_native_runtime::bindings::python::with_python(|py| {
                            !call.owners.as_ref().unwrap().0.failure_types.unconfirmed(py,error).unwrap_or(true)
                        }),
                    };
                    if confirmed {call.confirmed.store(true,Ordering::Release);}
                    result
                },
                None=>Err(crate::client::NativeQuarantined::new_err("input tensor adapter physical return unconfirmed")),
            }

        },|value,_|Ok(value),|error:PyErr|error,||Ok(()))
    }
}
    /// One-time explicit numerical adapter binding; callbacks perform no IO.
    pub(super) fn bind_input_projection(resources:&NativeResources,py:Python<'_>,allocation:Py<PyAny>,view:Py<PyAny>,inline:Py<PyAny>,target:String,default_cuda:Option<u32>)->PyResult<Py<InputProjection>> {
        allocation.bind(py).downcast::<pyo3::types::PyType>()?;
        if !view.bind(py).is_callable() || !inline.bind(py).is_callable() {
            return Err(PyTypeError::new_err("input projection requires numerical adapters"));
        }
        let (unknown,settled)=resources.physical_failure_types(py);
        let failure_types=omni_native_runtime::bindings::errors::PhysicalFailureTypes::new(py,unknown,settled)?;
        Py::new(py,InputProjection {resources:resources.clone(),adapters:Arc::new(Adapters {allocation,view,inline,target,default_cuda,failure_types})})
    }

#[cfg(test)]
mod retention_tests {
    use super::*;
    fn operation(py:Python<'_>,object:Py<PyAny>,confirmed:bool)->ProjectionCall {
        let module=py.import("omni_flow.data_flow.client.types").unwrap();
        let adapters=Adapters {allocation:module.getattr("AllocationInfo").unwrap().unbind(),view:py.None(),inline:py.None(),
            target:"cpu".into(),default_cuda:None,
            failure_types:omni_native_runtime::bindings::errors::PhysicalFailureTypes::new(py,Vec::new(),Vec::new()).unwrap()};
        ProjectionCall {owners:Some((Arc::new(adapters),Captured {grouped:false,
            groups:vec![vec![Field {key:"value".into_pyobject(py).unwrap().into_any().unbind(),items:vec![Item::Value(object)]}]],sources:Vec::new()},Vec::new())),
            confirmed:AtomicBool::new(confirmed)}
    }
    #[test]
    fn original_operation_retains_opaque_owner_on_unconfirmed_worker_return() {
        pyo3::prepare_freethreaded_python();
        omni_native_runtime::bindings::python::with_python(|py| {
            let module=PyModule::from_code(py,c"import weakref\nclass Input: pass\n",c"projection_owner.py",c"projection_owner").unwrap();
            for confirmed in [true,false] {
                let object=module.getattr("Input").unwrap().call0().unwrap();
                let weak=module.getattr("weakref").unwrap().getattr("ref").unwrap().call1((&object,)).unwrap();
                drop(operation(py,object.unbind(),confirmed));
                assert_eq!(weak.call0().unwrap().is_none(),confirmed);
            }
        });
    }
}
