//! Injected discovery/RPC SDK boundary for native distributed timeline collection.
//! Target selection, concurrent dispatch and response normalization remain Rust.

use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

use std::sync::Arc;
struct Target {
    role: String,
    host: Py<PyAny>,
    port: Py<PyAny>,
    ipc: Py<PyAny>,
    identity: String,
}
async fn request(sender:omni_native_runtime::bindings::dispatch::DispatchSender,server:Arc<Py<PyAny>>,target:Arc<Target>,path:String,body:serde_json::Value,timeout:f64)->Result<serde_json::Value,String> {
    let call=sender.call_async(move |py| {
        let kwargs=PyDict::new(py);
        kwargs.set_item("host",&target.host)?;kwargs.set_item("port",&target.port)?;
        kwargs.set_item("path",path)?;kwargs.set_item("json_data",crate::python_observability::values::output(py,&body)?)?;
        kwargs.set_item("http_timeout",timeout)?;kwargs.set_item("return_error",true)?;kwargs.set_item("ipc_path",&target.ipc)?;
        server.bind(py).call_method("send_request",(),Some(&kwargs)).map(Bound::unbind)
    },|py,result|result.and_then(|value|crate::python_observability::values::input(value.bind(py))).map_err(|error|error.to_string()))?;
    call.result.await.unwrap_or_else(||Err("timeline dispatcher closed".into()))
}
#[pyfunction]
#[pyo3(signature=(event_loop,port,dispatcher,server,roles,path,body,timeout=5.0,identify_targets=false,require_route=false))]
fn timeline_broadcast_sdk_async(
    py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
    dispatcher:&omni_native_runtime::bindings::dispatch::NativeDispatchPort,
    server:Py<PyAny>,roles:&Bound<'_,PyAny>,path:String,body:&Bound<'_,PyAny>,
    timeout:f64,identify_targets:bool,require_route:bool,
)->PyResult<Py<PyAny>> {
    let mut targets = vec![];
    for pair in roles.call_method0("items")?.try_iter()? {
        let pair = pair?;
        let role: String = pair.get_item(0)?.extract()?;
        for meta in pair.get_item(1)?.call_method0("values")?.try_iter()? {
            let meta = meta?;
            let host = meta
                .getattr("ip")
                .ok()
                .filter(|v| v.is_truthy().unwrap_or(false))
                .or_else(|| meta.getattr("host").ok())
                .map(Bound::unbind)
                .unwrap_or_else(|| py.None());
            let port = meta
                .getattr("port")
                .map(Bound::unbind)
                .unwrap_or_else(|_| py.None());
            let ipc = meta
                .getattr("ipc_path")
                .map(Bound::unbind)
                .unwrap_or_else(|_| py.None());
            let identity = format!("{}:{}", host.bind(py).str()?, port.bind(py).str()?);
            targets.push(Target {
                role: role.clone(),
                host,
                port,
                ipc,
                identity,
            });
        }
    }
    let body=crate::python_observability::values::input(body)?;
    let sender=dispatcher.sender()?;let server=Arc::new(server);
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
        async move {
            let results=omni_native_runtime::task::map_bounded(targets,32,move |target| {
                let sender=sender.clone();let server=server.clone();let body=body.clone();let path=path.clone();
                async move {
                    let target=Arc::new(target);
                    if require_route {
                        let status=request(sender.clone(),server.clone(),target.clone(),"/_role_status_".into(),serde_json::json!({}),5.).await;
                        match status.and_then(|raw|crate::observability::http::supports_route(raw,&path)) {
                            Ok(false)=>return None,
                            Ok(true)=>{},
                            Err(error)=>return Some((target.role.clone(),crate::python_observability::participant_result(Err(error),true,target.identity.clone()))),
                        }
                    }
                    let response=request(sender,server,target.clone(),path,body,timeout).await;
                    Some((target.role.clone(),crate::python_observability::participant_result(response,identify_targets,target.identity.clone())))
                }
            }).await.map_err(PyValueError::new_err)?;
            serde_json::to_value(crate::observability::collector::expand_native_participants(results.into_iter().flatten().collect())).map_err(|e|PyValueError::new_err(e.to_string()))
        },|value,py|crate::python_observability::values::output(py,&value),|error|error,||Ok(()))
}
pub(crate) fn register(module:&Bound<'_,PyModule>)->PyResult<()> {
    module.add_function(wrap_pyfunction!(timeline_broadcast_sdk_async,module)?)?;Ok(())
}
