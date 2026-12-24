//! Request teardown retains the original resource and sequence owners. All
//! native waits remain on the shared Rust runtime; Python lifecycle hooks are rejected.
use super::*;
use crate::sequence_cleanup::{Providers,Failure};

use omni_native_runtime::bindings::{dispatch::NativeDispatchPort, future::{NativeCompletionPort,bound_owned_future_to_python}, service_abi::{Service,ServiceFuture}};
#[pyclass(name="NativeRequestCleanup")]
#[derive(Clone)]
pub(crate) struct Cleanup {resources:NativeResources,providers:Providers,streams:Option<omni_native_runtime::cuda_stream::CudaStreams>,devices:Vec<u32>}
fn reject_cleanup_overrides(prepare:Option<(Py<PyAny>,bool)>,release:Option<(Py<PyAny>,bool)>)->PyResult<()> {
    if prepare.is_some() || release.is_some() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "request cleanup requires native Rust lifecycle bindings; Python prepare/release overrides are disabled"));
    }
    Ok(())
}
fn aggregate(mut errors:Vec<PyErr>)->PyResult<()> {
    if errors.is_empty(){return Ok(());}
    if errors.len()==1{return Err(errors.pop().unwrap());}
    Err(omni_native_runtime::bindings::python::with_python(|py| {
        let values=errors.into_iter().map(|e|e.into_value(py)).collect::<Vec<_>>();
        match py.import("omni_flow.data_flow.client.errors").and_then(|m|m.getattr("RequestCleanupError")).and_then(|t|t.call1((values,))) {
            Ok(value)=>PyErr::from_value(value),Err(error)=>error,
        }
    }))
}
impl Cleanup {
    fn capture(&self)->PyResult<HashMap<u32,u64>> {
        match &self.streams {Some(streams)=>streams.capture(&self.devices).map_err(PyRuntimeError::new_err),None=>Ok(HashMap::new())}
    }
    async fn release(&self,name:&str,session:Option<&str>,streams:HashMap<u32,u64>)->std::result::Result<(),Failure> {
        if let Some(request)=self.resources.client.cleanup_named_request_id(name,session)? {
            self.resources.release_tmp_owned(request,streams).await?;
        }
        Ok(())
    }
    async fn finish_owned(&self,name:String,session:Option<String>,cancel:bool,streams:HashMap<u32,u64>)->std::result::Result<Value,Failure> {
        let client=&self.resources.client;let mut errors=vec![];
        let original_generation=client.cleanup_named_request_id(&name,session.as_deref()).map_err(Failure::from)?;
        if cancel {if let Err(e)=client.cancel_named_request_async(&name,session.as_deref()).await {errors.push(Failure::from(e));}}
        let canonical_ready=errors.is_empty();
        // Close the one original publication context only at graph terminal,
        // after all provider submissions and before allocation handles release.
        if canonical_ready {
            if let Err(error)=self.providers.finish_publications_owned(&name,session.as_deref(),cancel).await {errors.push(error);}
        }
        // An unsealed producer cannot settle if canonical cancellation failed.
        if canonical_ready {
            let result=self.providers.prepare_owned(name.clone(),session.clone(),cancel).await;
            if let Err(e)=result {errors.push(e);}
        }
        // This is the real graph-call terminal, unlike idle Prepare. Keep
        // native preparation above and retire every original native
        // session writer before ending the graph request or admitting its
        // successor. Confirmed session history/KV remains a read owner.
        if canonical_ready {
            if let Err(error)=self.providers.terminal_owned(&name,session.as_deref(),cancel).await {errors.push(error);}
        }
        let mut cancel_attempted=cancel;
        if !errors.is_empty() && !cancel_attempted {
            if let Err(e)=client.cancel_named_request_async(&name,session.as_deref()).await {errors.push(Failure::from(e));}
            cancel_attempted=true;
        }
        // Always attempt independent Tmp fences, but retain the request on any
        // failure so retry can still observe its original grants and receipts.
        let result=async {
            if let Some(request)=client.cleanup_named_request_id(&name,session.as_deref())? {
                self.resources.release_tmp_mode_owned(request,streams,cancel_attempted).await?;
            }
            Ok::<_,Failure>(())
        }.await;
        let tmp_released=result.is_ok();
        if let Err(e)=result {errors.push(e);}
        if !errors.is_empty() && !cancel_attempted {
            if let Err(e)=client.cancel_named_request_async(&name,session.as_deref()).await {errors.push(Failure::from(e));}
        }
        if !errors.is_empty() && tmp_released {
            // A live Tmp view or unknown grant must remain retryable by its
            // original caller. Joining request retirement before it can release
            // that view would turn Busy into a self-dependent wait.
            // Coverage failure is terminal in MM. Replaying that logical barrier
            // cannot retire the request, so join the original cancellation and
            // release ledger directly after provider/temporary cleanup attempts.
            // Unknown fences still fail closed; never remove a successor name.
            if let Some(generation)=original_generation {
                if let Err(error)=client.finish_named_request_generation_async(
                    &name,session.as_deref(),generation,true).await {errors.push(error.into());}
            }
        }
        Failure::combine("request cleanup failed",errors,false)?;
        client.finish_named_request_with_integrity_async(&name,session.as_deref(),cancel,!cancel).await.map_err(Into::into)
    }
    async fn finish_native(&self,name:String,session:Option<String>,cancel:bool,streams:HashMap<u32,u64>)->PyResult<String> {
        self.finish_owned(name,session,cancel,streams).await
            .map(|value|value.to_string()).map_err(|failure|match failure {
                Failure::Group("request cleanup failed",errors)=>aggregate(errors.into_iter().map(Failure::into_python).collect()).unwrap_err(),
                error=>error.into_python(),
            })
    }
}
#[pymethods]
impl Cleanup {
    #[new]
    #[pyo3(signature=(resources,providers,stream_binding=None))]
    fn new(resources:&NativeResources,providers:&Providers,stream_binding:Option<(String,Vec<u32>)>)->PyResult<Self> {
        let (streams,devices)=match stream_binding {
            Some((path,devices))=>(Some(omni_native_runtime::cuda_stream::CudaStreams::load(std::path::Path::new(&path)).map_err(PyRuntimeError::new_err)?),devices),
            None=>(None,vec![]),
        };
        Ok(Self {resources:resources.clone(),providers:providers.clone(),streams,devices})
    }
    #[pyo3(signature=(name,session,cancel,prepare=None,release=None))]
    fn finish(&self,py:Python<'_>,name:String,session:Option<String>,cancel:bool,prepare:Option<(Py<PyAny>,bool)>,release:Option<(Py<PyAny>,bool)>)->PyResult<String> {
        reject_cleanup_overrides(prepare,release)?;
        let streams=py.without_gil(||self.capture())?;
        py.without_gil(||omni_native_runtime::task::block_on(self.finish_native(name,session,cancel,streams)))
    }
    #[pyo3(signature=(name,session,cancel,event_loop,port,prepare=None,release=None,dispatcher=None))]
    fn finish_async(&self,py:Python<'_>,name:String,session:Option<String>,cancel:bool,event_loop:Py<PyAny>,port:&NativeCompletionPort,prepare:Option<(Py<PyAny>,bool)>,release:Option<(Py<PyAny>,bool)>,dispatcher:Option<&NativeDispatchPort>)->PyResult<Py<PyAny>> {
        reject_cleanup_overrides(prepare,release)?;
        if dispatcher.is_some() {return Err(pyo3::exceptions::PyTypeError::new_err("native cleanup does not accept a Python dispatcher"));}
        let streams=py.without_gil(||self.capture())?;
        let owner=self.clone();
        bound_owned_future_to_python(py,event_loop,port,async move {owner.finish_native(name,session,cancel,streams).await},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),|e|e,||Ok(()))
    }
    fn export_service<'py>(&self,py:Python<'py>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        let service=omni_native_runtime::service_abi::ExportedService::new(Arc::new(self.clone()));
        pyo3::types::PyCapsule::new_with_destructor(py,service,Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
}
impl Service for Cleanup {
    fn execution_contract(&self)->omni_native_runtime::service_abi::ExecutionContract {omni_native_runtime::service_abi::ExecutionContract::NATIVE}
    fn call(&self,request:Vec<u8>)->ServiceFuture {
        let owner=self.clone();Box::pin(async move {
            use omni_flow_data_flow_v2::{sdk::bridge::CleanupCommand,protocol::Response};
            let result=async {
                let command:CleanupCommand=serde_json::from_slice(&request).map_err(|e|Failure::from(DataFlowError::Invalid(e.to_string())))?;
                match command {
                    CleanupCommand::Prepare {name,session,cancel}=>{owner.providers.prepare_owned(name,session,cancel).await?;Ok(Value::Null)},
                    CleanupCommand::Release {name,session,streams}=>{owner.release(&name,session.as_deref(),streams).await?;Ok(Value::Null)},
                    CleanupCommand::Finish {name,session,cancel,streams}=> {
                        owner.finish_owned(name,session,cancel,streams).await
                    }
                }
            }.await;
            let reply=match result {Ok(value)=>Response::ok(value),Err(e)=>{let failure=match e.native_only() {Ok(())=>e.into_native(),Err(error)=>error};Response::error(&failure)}};
            serde_json::to_vec(&reply).expect("cleanup response JSON")
        })
    }
}

#[cfg(test)]
mod native_cleanup_binding_tests {
    use super::*;
    #[test]
    fn cleanup_rejects_old_hook_slots_without_invoking_them() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            for asynchronous in [false,true] {
                // Deliberately not callable: rejection cannot inspect or call
                // user code, capture streams, cancel MM, or create a dispatcher.
                assert!(reject_cleanup_overrides(Some((py.None(),asynchronous)),None).is_err());
                assert!(reject_cleanup_overrides(None,Some((py.None(),asynchronous))).is_err());
            }
            assert!(reject_cleanup_overrides(None,None).is_ok());
        });
    }
}
