//! Typed handles, not a heuristic based on Python function names/decorators.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::extensions::{Implementation, CancelBinding};
use pyo3::{prelude::*, exceptions::PyTypeError};
use std::time::Duration;
#[pyclass(name="RustImplementation", frozen, module="omni_flow.control_flow._native")]
pub(crate) struct PythonImplementation {
    pub(crate) implementation: Implementation,
    pub(crate) cancel: Option<CancelBinding>,
    pub(crate) name: String,
}
#[pymethods]
impl PythonImplementation {
    fn require_native_framework(&self)->PyResult<()> {
        self.implementation.execution_contract().require_native_framework(&self.name,false)
            .map_err(PyTypeError::new_err)
    }
    #[new]
    #[pyo3(signature=(name,config=None,graphs=None,memory_service=None,registry=None,output_service=None,forward_service=None,media_scopes=None))]
    fn new(py:Python<'_>,name:String,config:Option<&Bound<'_,PyAny>>,graphs:Option<&Bound<'_,pyo3::types::PyDict>>,memory_service:Option<&Bound<'_,pyo3::types::PyCapsule>>,registry:Option<&crate::python_discovery::NativeServiceRegistry>,output_service:Option<(Py<pyo3::types::PyCapsule>,String)>,forward_service:Option<&Bound<'_,pyo3::types::PyCapsule>>,media_scopes:Option<&crate::python_roles::PythonRoleMediaScopes>)->PyResult<Self> {
        let config=config.map(crate::python_protocol::from_python).transpose()?.unwrap_or(serde_json::Value::Null);
        let mut context=crate::extensions::Context::default();
        context.media=media_scopes.map(|media|media.inner.clone());
        context.forward=forward_service.map(omni_native_runtime::bindings::service_abi::import_capsule).transpose()?;
        context.memory=memory_service.map(|service|omni_native_runtime::bindings::service_abi::import_capsule(service)
            .map(omni_flow_data_flow_v2::sdk::bridge::ClientBridge::new)).transpose()?;
        context.output=output_service.map(|(service,target)|omni_native_runtime::bindings::service_abi::import_capsule(service.bind(py))
            .map(|service|omni_flow_data_flow_v2::sdk::output::OutputBridge::new(service,target))).transpose()?;
        context.observations=registry.map(|registry|std::sync::Arc::new(crate::observability::http::NativeBroadcast(registry.registry())) as std::sync::Arc<dyn crate::observability::http::Broadcast>);
        context.discovery=registry.map(|registry|registry.registry());
        if let Some(graphs)=graphs {
            for (name,plan) in graphs {
                let graph_name: String = name.extract()?;
                if let Ok(compiled) = plan.extract::<PyRef<crate::python::PythonCompiledGraph>>() {
                    context.compiled_graphs.insert(graph_name, compiled.plan.clone());
                    continue;
                }
                let plan=plan.extract::<PyRef<crate::python_graph_call::PythonGraphStartPlan>>()?;
                context.compiled_graphs.insert(graph_name.clone(),plan.native.plan.engine.compiled_graph());
                context.graphs.insert(graph_name,crate::extensions::native_graph_client(std::sync::Arc::new(plan.native.clone())).map_err(crate::python_graph_call::error)?);
            }
        }
        let implementation=py.without_gil(||crate::extensions::linked_registry().resolve_with_context(&name,config,context)).map_err(crate::python_graph_call::error)?;
        let cancel=match &implementation {Implementation::Cancel(callback)=>Some(CancelBinding::new(callback.clone())),_=>None};
        Ok(Self {implementation,cancel,name})
    }
    #[getter] fn kind(&self)->&'static str {self.implementation.kind()}
    fn __repr__(&self)->String {format!("RustImplementation({:?}, kind={:?})",self.name,self.kind())}
    fn transform(&self,py:Python<'_>,value:&Bound<'_,PyAny>)->PyResult<Py<PyAny>> {
        let Implementation::Transform(transform)=&self.implementation else {return Err(PyTypeError::new_err("expected a Rust transform implementation"));};
        let value=crate::python_protocol::from_python(value)?;
        let transformed=py.without_gil(||transform.transform(value)).map_err(crate::python_graph_call::error)?;
        crate::python_payload::to_py(py,&transformed)
    }
    fn transform_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        value:&Bound<'_,PyAny>)->PyResult<Py<PyAny>> {
        let Implementation::Transform(transform)=&self.implementation else {return Err(PyTypeError::new_err("expected a Rust transform implementation"));};
        let binding=TransformBinding::Rust(transform.clone());
        let value=crate::python_protocol::from_python(value)?;
        // Same CPU owner as native HTTP conversion; no Python business worker.
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {binding.apply_observed(value,None).await},
            |value,py|crate::python_payload::to_py(py,&value),crate::python_graph_call::error,||Ok(()))
    }
    fn __call__(&self,py:Python<'_>,value:&Bound<'_,PyAny>)->PyResult<Py<PyAny>> {
        if let Implementation::LoadBalance(policy)|Implementation::NativeLoadBalance(policy)=self.implementation {
            let meta:crate::discovery::policy::LoadBalanceMeta=crate::python_protocol::from_python(value)?;
            let selected=py.without_gil(||policy(&meta)).map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
            meta.validate_decision(&selected).map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
            return crate::python_payload::to_py(py,&serde_json::json!(selected));
        }
        self.transform(py,value)
    }
    #[pyo3(signature=(event_loop,port,context,timeout_s=5.))]
    fn cancel_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,context:&Bound<'_,PyAny>,timeout_s:f64)->PyResult<Py<PyAny>> {
        let callback=self.cancel.as_ref().ok_or_else(||PyTypeError::new_err("expected a Rust cancel implementation"))?;
        if !timeout_s.is_finite() || timeout_s<=0. {return Err(pyo3::exceptions::PyValueError::new_err("timeout_s must be finite and positive"));}
        let context=context.extract::<PyRef<crate::python_roles::cancel_values::PythonInterfaceCancelContext>>()?.native(py)?;
        let future=callback.invoke(context,Duration::try_from_secs_f64(timeout_s).map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?);
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,future,
            |result,py|Ok(Py::new(py,crate::python_roles::cancel_values::PythonHookResult::from_native(py,result)?)?.into_any()),crate::python_graph_call::error,||Ok(()))
    }
}
pub(crate) fn register(module:&Bound<'_,PyModule>)->PyResult<()> {module.add_class::<PythonImplementation>()}

#[derive(Clone)]
pub(crate) enum TransformBinding {
    Rust(std::sync::Arc<dyn crate::extensions::Transform>),
    Python(std::sync::Arc<Py<PyAny>>),
}
// Native CPU milestones are separate from interpreter/GIL business stages.
// Observers are installed only by diagnostic HTTP captures; no shared ABI changes.
// Queued→Running is continuation admission; Running→Finished is conversion wall
// time (not thread CPU time); Finished→Resumed includes completion/wakeup delay.
pub(crate) enum NativeTransformStage {Queued, Running, Finished, Resumed}
pub(crate) type NativeTransformObserver = std::sync::Arc<dyn Fn(NativeTransformStage) + Send + Sync>;
impl TransformBinding {
    pub(crate) async fn apply_native_observed(&self,value:serde_json::Value,
        observer:Option<NativeTransformObserver>)->crate::Result<serde_json::Value> {
        let Self::Rust(transform)=self else {
            return Err(crate::Error::Protocol("native conversion requires a Rust transform".into()));
        };
        let transform=transform.clone();
        let running=observer.clone();
        if let Some(observer)=&observer {observer(NativeTransformStage::Queued);}
        // Await the existing native CPU owner, including physical completion
        // after disconnect. Diagnostics never change resource ownership.
        let result=omni_native_runtime::task::submit_cpu(move || {
            if let Some(observer)=&running {observer(NativeTransformStage::Running);}
            let result=transform.transform(value);
            if let Some(observer)=&running {observer(NativeTransformStage::Finished);}
            result
        }).map_err(|e|crate::Error::Runtime(e.into()))?.await;
        if let Some(observer)=&observer {observer(NativeTransformStage::Resumed);}
        result.ok_or_else(||crate::Error::Runtime("native request converter stopped".into()))?
    }
    pub(crate) async fn apply_observed(&self,value:serde_json::Value,
        observer:Option<omni_native_runtime::bindings::business::BusinessObserver>)->crate::Result<serde_json::Value> {
        match self {
            Self::Rust(_)=>self.apply_native_observed(value,None).await,
            Self::Python(callback)=> {
                let callback=callback.clone();
                let mut worker=omni_native_runtime::bindings::business::PinnedWorker::new().map_err(crate::python_execution::callback_error)?;
                if let Some(observer)=observer {worker=worker.observed(observer);}
                worker.call(move |py| {
                    let input=crate::python_protocol::to_python(py,&value)?;
                    let output=callback.call1(py,(input,))?;
                    crate::python_protocol::from_python(output.bind(py))
                }).map_err(crate::python_execution::callback_error)?.await
                    .ok_or_else(||crate::Error::Runtime("HTTP request converter stopped".into()))?
                    .map_err(crate::python_execution::callback_error)
            }
        }
    }
    pub(crate) fn is_async(&self,py:Python<'_>)->PyResult<bool> {
        let Self::Python(callback)=self else {return Ok(false);};
        let inspect=py.import("inspect")?;
        if inspect.call_method1("iscoroutinefunction",(callback.bind(py),))?.is_truthy()? {return Ok(true);}
        match callback.bind(py).getattr("__call__") {
            Ok(call)=>inspect.call_method1("iscoroutinefunction",(call,))?.is_truthy(),
            Err(error) if error.is_instance_of::<pyo3::exceptions::PyAttributeError>(py)=>Ok(false),
            Err(error)=>Err(error),
        }
    }
    pub(crate) async fn apply_awaitable(&self,value:serde_json::Value,
        dispatcher:&omni_native_runtime::bindings::dispatch::DispatchSender,
        cancellation:&tokio_util::sync::CancellationToken,
        observer:Option<omni_native_runtime::bindings::business::BusinessObserver>)->crate::Result<serde_json::Value> {
        let Self::Python(callback)=self else {return self.apply_observed(value,observer).await;};
        use omni_native_runtime::bindings::business::BusinessStage;
        let callback=callback.clone();
        if let Some(observer)=&observer {observer(BusinessStage::Queued);}
        let finished=observer.clone();
        let call=dispatcher.call_async(move |py| {
            // Owner-loop queueing and interpreter availability share this
            // boundary; do not fabricate a separate GIL acquisition timestamp.
            if let Some(observer)=&observer {observer(BusinessStage::OwnerLoopEntered);}
            callback.call1(py,(crate::python_protocol::to_python(py,&value)?,))
        },move |py,result| {
            let result=result.and_then(|value|crate::python_protocol::from_python(value.bind(py)))
                .map_err(crate::python_execution::callback_error);
            if let Some(observer)=&finished {observer(BusinessStage::PythonReturned);}
            result
        }).map_err(crate::Error::Runtime)?;
        let mut result=call.result;
        tokio::select! {biased;
            result=&mut result=>result,
            _=cancellation.cancelled()=> {
                call.cancellation.cancel();
                // Accepted finally blocks still own request resources.
                result.await
            }
        }.ok_or_else(||crate::Error::Runtime("HTTP asynchronous converter stopped".into()))?
    }
    pub(crate) fn bind(py:Python<'_>,value:Py<PyAny>)->PyResult<Self> {
        if let Ok(binding)=value.extract::<PyRef<PythonImplementation>>(py) {
            return match &binding.implementation {
                Implementation::Transform(transform)=>Ok(Self::Rust(transform.clone())),
                _=>Err(PyTypeError::new_err("converter requires a Rust transform implementation")),
            };
        }
        if !value.bind(py).is_callable() {return Err(PyTypeError::new_err("converter must be callable or a Rust transform"));}
        Ok(Self::Python(std::sync::Arc::new(value)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Identity;
    impl crate::extensions::Transform for Identity {
        fn transform(&self,value:serde_json::Value)->crate::Result<serde_json::Value>{Ok(value)}
    }
    #[test]
    fn explicit_handle_resolves_type_once_and_transforms_without_python_callback() {
        pyo3::prepare_freethreaded_python();
        crate::extensions::linked_registry().register("test.explicit.transform",std::sync::Arc::new(|_|Ok(Implementation::Transform(std::sync::Arc::new(Identity))))).unwrap();
        Python::with_gil(|py| {
            assert!(PythonImplementation::new(py,"test.not.linked".into(),None,None,None,None,None,None,None).is_err());
            let value=PythonImplementation::new(py,"test.explicit.transform".into(),None,None,None,None,None,None,None).unwrap();
            assert_eq!(value.kind(),"transform");
            let input=crate::python_payload::to_py(py,&serde_json::json!({"unicode":"音频","frame":[1,2]})).unwrap();
            let output=value.__call__(py,input.bind(py)).unwrap();
            assert!(output.bind(py).eq(input.bind(py)).unwrap());
            let value=Py::new(py,value).unwrap().into_any();
            assert!(matches!(TransformBinding::bind(py,value).unwrap(),TransformBinding::Rust(_)));
        });
    }
}
