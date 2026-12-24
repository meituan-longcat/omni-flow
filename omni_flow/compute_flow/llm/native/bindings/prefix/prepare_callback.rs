//! Sequence IO orchestration for actual asynchronous provider overrides.
//! The existing IO context owns sync, staged-input folding and commit. Only
//! the user provider callback crosses into Python, under the shared dispatcher.
use super::*;

#[pyfunction]
#[pyo3(signature=(callback,request,io_context,event_loop,port,executor=None,callback_owners=None,dispatcher=None,callback_scope=None))]
fn prepare_callback_async(py:Python<'_>,callback:Py<PyAny>,request:Py<PyAny>,
    io_context:&crate::sequence_io_state::PrepareContext,event_loop:Py<PyAny>,
    port:&omni_native_runtime::bindings::future::NativeCompletionPort,
    executor:Option<&Bound<'_,PyAny>>,callback_owners:Option<Py<PyAny>>,
    dispatcher:Option<&NativeDispatchPort>,callback_scope:Option<Py<PyAny>>)->PyResult<Py<PyAny>> {
    if !py.import("omni_flow.utils.native_runtime.callbacks")?.getattr("is_async_callable")?
        .call1((callback.bind(py),))?.is_truthy()? {
        return Err(PyValueError::new_err("sequence provider must implement asynchronous preparation"));
    }
    let calls=Calls::capture(py,executor,callback_owners,dispatcher,callback_scope)?;
    let io=io_context.clone();
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
        let input=io.enter(request).await?;
        let request=omni_native_runtime::bindings::python::with_python(|py|input.request.clone_ref(py));
        // On failure staged rows remain under their original IO state. On
        // observer cancellation the accepted callback physically drains before
        // success commits those rows and releases the existing lane guard.
        let prepared=calls.call(callback,vec![request]).await?;
        input.finish()?;
        Ok(prepared)
    },|value:Py<PyAny>,_|Ok(value),|error|error,||Ok(()))
}

#[pyfunction]
#[pyo3(signature=(callback,request,io_context,event_loop,port,executor=None,callback_owners=None,dispatcher=None,callback_scope=None))]
fn prepare_many_callback_async(py:Python<'_>,callback:Py<PyAny>,request:Py<PyAny>,
    io_context:&crate::sequence_io_state::PrepareContext,event_loop:Py<PyAny>,
    port:&omni_native_runtime::bindings::future::NativeCompletionPort,
    executor:Option<&Bound<'_,PyAny>>,callback_owners:Option<Py<PyAny>>,
    dispatcher:Option<&NativeDispatchPort>,callback_scope:Option<Py<PyAny>>)->PyResult<Py<PyAny>> {
    if !py.import("omni_flow.utils.native_runtime.callbacks")?.getattr("is_async_callable")?
        .call1((callback.bind(py),))?.is_truthy()? {
        return Err(PyValueError::new_err("page-list provider must implement asynchronous preparation"));
    }
    let calls=Calls::capture(py,executor,callback_owners,dispatcher,callback_scope)?;
    let io=io_context.clone();let session=request.bind(py).getattr("session_id")?.extract::<String>()?;
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
        let _lane=io.enter_lane(session).await?;
        calls.call(callback,vec![request]).await
    },|value:Py<PyAny>,_|Ok(value),|error|error,||Ok(()))
}

/// Signal the existing compute-session owner, then cancel native waiters or
/// invoke the actual async manager override, in one physical completion fence.
#[pyfunction]
#[pyo3(signature=(registry,key,event_loop,port,client=None,callback=None,executor=None,callback_owners=None,dispatcher=None,callback_scope=None))]
fn cancel_sequence_async(py:Python<'_>,registry:&crate::sequence_provider_state::ProviderState,
    key:(String,String),event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
    client:Option<&Client>,callback:Option<Py<PyAny>>,executor:Option<&Bound<'_,PyAny>>,
    callback_owners:Option<Py<PyAny>>,dispatcher:Option<&NativeDispatchPort>,callback_scope:Option<Py<PyAny>>)->PyResult<Py<PyAny>> {
    if client.is_some()==callback.is_some() {
        return Err(PyValueError::new_err("sequence cancellation requires exactly one native client or async override"));
    }
    if let Some(callback)=&callback {
        if !py.import("omni_flow.utils.native_runtime.callbacks")?.getattr("is_async_callable")?
            .call1((callback.bind(py),))?.is_truthy()? {
            return Err(PyValueError::new_err("sequence cancellation override must be asynchronous"));
        }
    }
    let calls=Calls::capture(py,executor,callback_owners,dispatcher,callback_scope)?;
    let registry=registry.clone();let client=client.map(|client|client.inner.clone());
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
        if registry.signal_request(&key).await? {
            return omni_native_runtime::bindings::python::with_python(|py|
                crate::value::project(py,&serde_json::json!({"signalled":true})).map(Bound::unbind));
        }
        if let Some(client)=client {
            let result=client.cancel_named_request_async(&key.0,Some(&key.1)).await.map_err(error)?;
            omni_native_runtime::bindings::python::with_python(|py|crate::value::project(py,&result).map(Bound::unbind))
        } else {
            calls.call(callback.expect("validated async cancellation callback"),vec![]).await
        }
    },|value:Py<PyAny>,_|Ok(value),|error|error,||Ok(()))
}

/// Allocation cancellation has one native retry owner, including custom hooks.
#[pyfunction]
#[pyo3(signature=(epoch,key,registry=None,client=None,callback=None,executor=None,callback_owners=None,dispatcher=None,callback_scope=None))]
fn submit_allocation_cancel(py:Python<'_>,epoch:&crate::compute_admission::Epoch,
    key:(String,String),
    registry:Option<&crate::sequence_provider_state::ProviderState>,client:Option<&Client>,
    callback:Option<Py<PyAny>>,executor:Option<&Bound<'_,PyAny>>,callback_owners:Option<Py<PyAny>>,
    dispatcher:Option<&NativeDispatchPort>,callback_scope:Option<Py<PyAny>>)->PyResult<AllocationCancel> {
    epoch.check()?;
    if client.is_some()==callback.is_some() {
        return Err(PyValueError::new_err("allocation cancellation requires exactly one native client or async override"));
    }
    if let Some(callback)=&callback {
        if !py.import("omni_flow.utils.native_runtime.callbacks")?.getattr("is_async_callable")?
            .call1((callback.bind(py),))?.is_truthy()? {
            return Err(PyValueError::new_err("allocation cancellation override must be asynchronous"));
        }
    }
    let calls=Calls::capture(py,executor,callback_owners,dispatcher,callback_scope)?;
    let epoch=epoch.epoch.clone();let registry=registry.cloned();let client=client.map(|v|v.inner.clone());
    let pending=omni_native_runtime::io::submit(async move {
        let fatal=std::sync::Mutex::new(None);
        let outcome=epoch.cancel_with(|| async {
            if let Some(registry)=&registry {
                if registry.signal_request_native(&key).await.map_err(|e|e.to_string())? {return Ok(true);}
            }
            if let Some(client)=&client {
                let result=client.cancel_named_request_async(&key.0,Some(&key.1)).await.map_err(|e|e.to_string())?;
                Ok(result.get("signalled").and_then(serde_json::Value::as_bool)==Some(true))
            } else {
                let callback=omni_native_runtime::bindings::python::with_python(|py|callback.as_ref().unwrap().clone_ref(py));
                let result=match calls.call(callback,vec![]).await {
                    Ok(result)=>result,
                    Err(error)=>{
                        let retry=omni_native_runtime::bindings::python::with_python(|py|
                            error.is_instance_of::<pyo3::exceptions::PyException>(py));
                        if retry {return Err(error.to_string());}
                        // BaseException (including business cancellation) must
                        // not turn into retries. Retain it through physical IO.
                        *fatal.lock().unwrap()=Some(error);
                        return Ok(true);
                    }
                };
                omni_native_runtime::bindings::python::with_python(|py| {
                    let value=result.bind(py);
                    if !value.is_instance(&py.import("collections.abc")?.getattr("Mapping")?)? {return Ok(false);}
                    Ok(value.call_method1("get",("signalled",))?.is(&true.into_pyobject(py)?.to_owned()))
                }).map_err(|e:PyErr|e.to_string())
            }
        }).await;
        if let Some(error)=fatal.into_inner().unwrap() {return Err(Arc::new(error));}
        Ok(outcome)
    }).map_err(|e|PyRuntimeError::new_err(e.to_string()))?;
    Ok(AllocationCancel {receipt:omni_native_runtime::io::receipt::Receipt::new(pending)})
}

#[pyclass(name="NativeAllocationCancel")]
struct AllocationCancel {
    receipt:omni_native_runtime::io::receipt::Receipt<Result<omni_flow_llm_engine::admission::CancelOutcome,Arc<PyErr>>>,
}
#[pymethods]
impl AllocationCancel {
    fn join_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let receipt=self.receipt.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            receipt.observe(true).await.map_err(|e|PyRuntimeError::new_err(e.to_string()))?
                .ok_or_else(||PyRuntimeError::new_err("allocation cancel receipt missing"))?
                .map_err(|error|omni_native_runtime::bindings::python::with_python(|py|error.clone_ref(py)))
        },|value,py|crate::value::project(py,&serde_json::to_value(value).map_err(|e|PyValueError::new_err(e.to_string()))?).map(Bound::unbind),
        |error|error,||Ok(()))
    }
}

pub(super) fn register(module:&Bound<'_,PyModule>)->PyResult<()> {
    module.add_function(wrap_pyfunction!(prepare_many_callback_async,module)?)?;
    module.add_function(wrap_pyfunction!(cancel_sequence_async,module)?)?;
    module.add_function(wrap_pyfunction!(submit_allocation_cancel,module)?)?;
    module.add_class::<AllocationCancel>()?;
    module.add_function(wrap_pyfunction!(prepare_callback_async,module)?)
}
