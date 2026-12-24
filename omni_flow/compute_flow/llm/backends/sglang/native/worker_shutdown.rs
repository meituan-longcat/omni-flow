//! Scheduler-thread numerical teardown, followed by original native MM closes.
//! This binding owns the shutdown sequence, not model allocations or leases.
use crate::{endpoint_completion::NativeEndpointCompletion,resources::{NativeResources,manager_close::Plan}};
use omni_native_runtime::{io::StateMutex,bindings::python::PythonBoundary as _};
use pyo3::{prelude::*,exceptions::{PyRuntimeError,PyValueError,PyAttributeError},types::PyDict};
use std::sync::{Arc,atomic::{AtomicBool,Ordering}};

struct Manager {object:Py<PyAny>,resources:NativeResources}
struct Shutdown {
    bridge:Py<PyAny>,numerical:Py<PyAny>,managers:Vec<Manager>,
    started:AtomicBool,preparing:AtomicBool,
    prepared:StateMutex<Option<Vec<(NativeResources,Plan)>>>,
}
impl Shutdown {
    fn ensure_drained(&self,py:Python<'_>)->PyResult<()> {
        let bridge=self.bridge.bind(py).call0()?;
        if bridge.is_none() {return Err(PyRuntimeError::new_err("worker shutdown bridge no longer exists"));}
        let rpc=bridge.getattr("rpc")?;
        // Native dispatch already reserved its exact Invoking Entry. Only
        // that current stack entry may be excluded; every earlier response,
        // embedding and generation still owns its physical completion.
        if rpc.getattr("completions")?.extract::<PyRef<'_,crate::rpc_completions::NativeRpcCompletions>>()?
                .pending_outside_dispatch_owned()?
            || rpc.getattr("embedding")?.extract::<PyRef<'_,crate::embedding_control::NativeEmbeddingControl>>()?.pending()? {
            return Err(PyRuntimeError::new_err("worker shutdown requires drained original RPC owners"));
        }
        match bridge.getattr("preparation") {
            Ok(preparation) if preparation.is_truthy()?=>return Err(PyRuntimeError::new_err("worker shutdown requires drained generation Entries")),
            Ok(_)=>{},Err(error) if error.is_instance_of::<PyAttributeError>(py)=>{},Err(error)=>return Err(error),
        }
        let scheduler=bridge.getattr("scheduler")?;
        let waiting=match scheduler.getattr("waiting_queue") {Ok(queue)=>queue.len()?,Err(error) if error.is_instance_of::<PyAttributeError>(py)=>0,Err(error)=>return Err(error)};
        if waiting!=0 {
            return Err(PyRuntimeError::new_err("worker shutdown requires an empty scheduler intake"));
        }
        for name in ["running_batch","cur_batch","last_batch"] {
            let batch=match scheduler.getattr(name) {Ok(batch)=>batch,Err(error) if error.is_instance_of::<PyAttributeError>(py)=>continue,Err(error)=>return Err(error)};
            if batch.is_none() {continue;}
            let requests=batch.getattr("reqs")?;
            for request in requests.try_iter()? {
                if !request?.call_method0("finished")?.is_truthy()? {
                    return Err(PyRuntimeError::new_err("worker shutdown requires completed numerical requests"));
                }
            }
        }
        for manager in &self.managers {manager.resources.ensure_retained_drained().map_err(crate::client::error)?;}
        Ok(())
    }
    fn capture_managers(&self,py:Python<'_>)->PyResult<Vec<(NativeResources,Plan)>> {
        let mut plans=Vec::with_capacity(self.managers.len());
        for binding in &self.managers {
            let manager=binding.object.bind(py);
            let actual=manager.getattr("_resources")?;
            let actual=actual.extract::<PyRef<'_,NativeResources>>()?;
            if !actual.same_owner(&binding.resources) {
                return Err(PyValueError::new_err("worker manager resource owner changed after startup"));
            }
            let streams=manager.getattr("_native_cuda_streams")?;
            let streams=if streams.is_none() {"{}".to_string()} else {
                let reader=streams.extract::<PyRef<'_,omni_native_runtime::bindings::cuda_stream::Streams>>()?.reader();
                let values=py.without_gil(||reader.capture_bound()).map_err(PyRuntimeError::new_err)?;
                serde_json::to_string(&values).map_err(|e|PyValueError::new_err(e.to_string()))?
            };
            let models=manager.getattr("_models")?;
            let tensors=manager.getattr("_model_tensors")?;
            let plan=Plan::capture(&binding.resources,models.downcast::<PyDict>()?,tensors.downcast::<PyDict>()?,
                manager.getattr("_capacity_request")?.extract()?,&streams)?;
            plans.push((binding.resources.clone(),plan));
        }
        Ok(plans)
    }
}

#[pyclass(frozen)]
pub(crate) struct NativeWorkerShutdownEndpoint {owner:Arc<Shutdown>,prepare:bool,scope:Py<PyAny>}
#[pymethods]
impl NativeWorkerShutdownEndpoint {
    #[getter] fn _sglang_rpc_node_local(&self)->bool {true}
    #[getter] fn _sglang_native_completion_version(&self)->u32 {1}
    #[getter] fn _sglang_rpc_scope(&self,py:Python<'_>)->Py<PyAny> {self.scope.clone_ref(py)}
    #[getter] fn started(&self)->bool {self.owner.started.load(Ordering::Acquire)}
    fn __call__(&self,py:Python<'_>)->PyResult<NativeEndpointCompletion> {
        self.invoke_native(py,())
    }
}
impl NativeWorkerShutdownEndpoint {
    pub(crate) fn started_owned(&self)->bool {self.owner.started.load(Ordering::Acquire)}
    pub(crate) fn operation_contract(&self)->&'static str {
        if self.prepare {"worker.prepare_shutdown"} else {"worker.close_resources"}
    }
    pub(crate) fn stage_scope_owned(&self,py:Python<'_>)->Py<PyAny> {self.scope.clone_ref(py)}
    pub(crate) fn validate_native(&self,parameters:&serde_json::Value)->PyResult<()> {
        if !parameters.as_object().is_some_and(|value|value.is_empty()) {
            return Err(PyValueError::new_err("worker shutdown requires an empty parameter object"));
        }
        Ok(())
    }
    pub(crate) fn invoke_native(&self,py:Python<'_>,_prepared:())->PyResult<NativeEndpointCompletion> {
        let owner=self.owner.clone();
        if self.prepare {
            if owner.preparing.swap(true,Ordering::AcqRel) {return Err(PyRuntimeError::new_err("worker numerical shutdown is already active"));}
            let result=(||->PyResult<()> {
                if owner.prepared.try_lock().ok_or_else(||PyRuntimeError::new_err("worker shutdown close is active"))?.is_some() {return Ok(());}
                owner.ensure_drained(py)?;
                let bridge=owner.bridge.bind(py).call0()?;
                match bridge.getattr("preparation") {
                    Ok(value) if !value.is_none()=> {
                        value.extract::<PyRef<'_,crate::compute_control::scheduler_binding::NativeGenerationScheduler>>()?
                            .quiesce_for_shutdown_owned()?;
                    },
                    Ok(_)=>{},Err(error) if error.is_instance_of::<PyAttributeError>(py)=>{},Err(error)=>return Err(error),
                }
                bridge.getattr("rpc")?.getattr("embedding")?
                    .extract::<PyRef<'_,crate::embedding_control::NativeEmbeddingControl>>()?
                    .quiesce_for_shutdown_owned()?;
                owner.started.store(true,Ordering::Release);
                // The actual SGLang endpoint runs on its numerical scheduler
                // thread. This callback synchronizes explicit devices and drops
                // model/graph views only: it performs no resource IO or wait.
                let bridge=owner.bridge.bind(py).call0()?;
                if bridge.is_none() {return Err(PyRuntimeError::new_err("worker shutdown bridge no longer exists"));}
                owner.numerical.bind(py).call1((bridge,))?;
                let _ = crate::forward_handoff::request_batch::clear_pinned_h2d_rings(py);
                let plans=owner.capture_managers(py)?;
                *owner.prepared.try_lock().ok_or_else(||PyRuntimeError::new_err("worker shutdown close is active"))?=Some(plans);
                Ok(())
            })();
            owner.preparing.store(false,Ordering::Release);
            // Capture the numerical exception on its actual Python boundary.
            // The native completion task must not acquire the GIL to normalize it.
            let result=result.map_err(|error|crate::sequence_cleanup::Failure::from(
                omni_flow_data_flow_v2::DataFlowError::Quarantined(
                    omni_native_runtime::bindings::python::error_diagnostic(py,&error,&[]))));
            return NativeEndpointCompletion::submit_owned(async move {result});
        }
        NativeEndpointCompletion::submit_owned(async move {
            let plans=owner.prepared.lock_async().await;
            let plans=plans.as_ref().ok_or_else(||omni_flow_data_flow_v2::DataFlowError::Invalid(
                "resource close requires the original numerical shutdown fence".into()))?;
            for (resources,plan) in plans {resources.close_manager_owned(plan.clone()).await?;}
            Ok(())
        })
    }
}

#[pyfunction]
pub(crate) fn bind_worker_shutdown(py:Python<'_>,bridge:Py<PyAny>,numerical:Py<PyAny>,managers:Vec<Py<PyAny>>,scope:Py<PyAny>)
    ->PyResult<(NativeWorkerShutdownEndpoint,NativeWorkerShutdownEndpoint)> {
    if !numerical.bind(py).is_callable() {return Err(PyValueError::new_err("worker shutdown requires an explicit numerical callback"));}
    let mut captured=Vec::new();
    for manager in managers {
        // Startup-only validation preserves the explicit native implementation
        // contract rather than bypassing inherited or instance overrides.
        manager.bind(py).call_method0("_validate_native_close")?;
        let resource=manager.bind(py).getattr("_resources")?;
        let resources=resource.extract::<PyRef<'_,NativeResources>>()?.clone();
        if captured.iter().any(|item:&Manager|item.object.is(&manager)) {continue;}
        captured.push(Manager {object:manager,resources});
    }
    // Endpoints are installed on the bridge: retain a weak projection to
    // avoid an opaque Rust/Python cycle keeping the worker alive forever.
    let bridge=py.import("weakref")?.call_method1("ref",(bridge,))?.unbind();
    let owner=Arc::new(Shutdown {bridge,numerical,managers:captured,started:AtomicBool::new(false),preparing:AtomicBool::new(false),prepared:StateMutex::new(None)});
    Ok((NativeWorkerShutdownEndpoint {owner:owner.clone(),prepare:true,scope:scope.clone_ref(py)},
        NativeWorkerShutdownEndpoint {owner,prepare:false,scope}))
}
