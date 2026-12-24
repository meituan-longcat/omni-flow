//! Framework batching for explicitly overridden async business providers.
//! Built-in KV preparation calls its Rust SDK directly, not this adapter.
use super::*;
use pyo3::types::PyDict;

pub(super) fn page_list_requests(py:Python<'_>,req:&Bound<'_,PyAny>)->PyResult<Vec<(String,Py<PyAny>)>> {
    let request_type=py.import("omni_flow.data_flow.client.protocol.sequence")?.getattr("PrepareRequest")?;
    let mut pending=vec![];let mut names=std::collections::HashSet::new();
    for item in req.getattr("lists")?.try_iter()? {
        let item=item?;let name=item.getattr("list_id")?.extract::<String>()?;if !names.insert(name.clone()) {return Err(PyValueError::new_err("page list IDs must be unique"));}
        let fields=PyDict::new(py);
        for field in ["session_id","request_id","purpose"] {fields.set_item(field,req.getattr(field)?)?;}
        fields.set_item("history",false)?;fields.set_item("kv",true)?;
        for field in ["binding","page_size","allocation_intent","metadata"] {fields.set_item(field,item.getattr(field)?)?;}
        pending.push((name,request_type.call((),Some(&fields))?.unbind()));
    }
    Ok(pending)
}

#[pyfunction]
#[pyo3(signature=(provider,request,event_loop,port,executor=None,callback_owners=None,dispatcher=None,callback_scope=None,io_context=None))]
fn prepare_many_callbacks_async(py:Python<'_>,provider:Py<PyAny>,request:Py<PyAny>,
    event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
    executor:Option<&Bound<'_,PyAny>>,callback_owners:Option<Py<PyAny>>,dispatcher:Option<&NativeDispatchPort>,callback_scope:Option<Py<PyAny>>,
    io_context:Option<&crate::sequence_io_state::PrepareContext>)->PyResult<Py<PyAny>> {
    let calls=Calls::capture(py,executor,callback_owners,dispatcher,callback_scope)?;
    let bound=provider.bind(py);
    let method=match bound.getattr("match_alloc_async").ok().filter(|value|value.is_callable()) {
        Some(method)=>method,None=>bound.getattr("prepare_async")?,
    };
    let is_async=py.import("omni_flow.utils.native_runtime.callbacks")?.getattr("is_async_callable")?;
    if !is_async.call1((&method,))?.is_truthy()? {return Err(PyValueError::new_err("page-list provider must implement async preparation"));}
    let method=method.unbind();let req=request.bind(py);
    let key=(req.getattr("request_id")?.extract::<String>()?,req.getattr("session_id")?.extract::<String>()?);
    let pending=page_list_requests(py,req)?;
    let io_context=io_context.cloned();
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
        let _lane=match io_context {Some(io)=>Some(io.enter_lane(key.1.clone()).await?),None=>None};
        let mut results:Vec<(String,Py<PyAny>)>=vec![];
        for (name,request) in pending {
            let callback=omni_native_runtime::bindings::python::with_python(|py|method.clone_ref(py));
            match calls.call(callback,vec![request]).await {
                Ok(prepared)=>results.push((name,prepared)),
                Err(primary)=>{
                    let mut release=results.is_empty();let mut errors=vec![primary];
                    for (_,prepared) in results.iter().rev() {
                        let cleanup=omni_native_runtime::bindings::python::with_python(|py| {
                            let lease=prepared.bind(py).getattr("lease").ok();
                            lease.map(|lease| {
                                match crate::sequence_cleanup::Handle::capture(&lease) {
                                    Ok(handle)=>(Some(handle),None),
                                    Err(_)=>(None,lease.getattr("close_async").ok().filter(|method|method.is_callable()).map(Bound::unbind)),
                                }
                            }).unwrap_or((None,None))
                        });
                        let result=match cleanup {
                            (Some(handle),_)=>handle.close().await,
                            (_,Some(callback))=>calls.call(callback,vec![]).await.map(|_|()),
                            _=>{release=true;Ok(())},
                        };
                        if let Err(error)=result {errors.push(error);}
                    }
                    if release {
                        let callback=omni_native_runtime::bindings::python::with_python(|py| {
                            Ok::<_,PyErr>((provider.bind(py).getattr("release_async")?.unbind(),
                                vec![key.0.clone().into_pyobject(py)?.into_any().unbind(),key.1.clone().into_pyobject(py)?.into_any().unbind()]))
                        });
                        match callback {
                            Ok((callback,args))=>if let Err(error)=calls.call(callback,args).await {errors.push(error);},
                            Err(error)=>errors.push(error),
                        }
                    }
                    crate::sequence_cleanup::combined("page-list preparation and cleanup failed",errors)?;
                    unreachable!();
                }
            }
        }
        omni_native_runtime::bindings::python::with_python(|py| {
            let result=PyDict::new(py);for (name,prepared) in results {result.set_item(name,prepared)?;}
            Ok(result.into_any().unbind())
        })
    },|value:Py<PyAny>,_|Ok(value),|error|error,||Ok(()))
}
pub(super) fn register(module:&Bound<'_,PyModule>)->PyResult<()> {
    module.add_function(wrap_pyfunction!(prepare_many_callbacks_async,module)?)
}
