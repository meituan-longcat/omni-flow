//! Fixed Role initialization. Native DF admission never calls Python; injected
//! Resource lifetime is owned by the original native Data Flow request.
use super::callback_error;
use crate::roles::lease_boundary::RoleLeaseBoundary;
use crate::roles::resources::RequestResourceCoordinator;
use crate::{Error, Result};
use omni_flow_data_flow_v2::sdk::bridge::{ClientBridge,CleanupBridge,CleanupCommand,RequestBinding,RequestScope};
use omni_native_runtime::bindings::dispatch::DispatchSender;
use omni_native_runtime::bindings::python::PythonBoundary as _;
use pyo3::prelude::*;
use std::sync::{Arc, Mutex};

/// Default teardown calls the retained DF owner through the versioned ABI.
/// GPU stream TLS is captured natively on the original owner thread.
#[derive(Clone)]
pub(crate) struct NativeCleanup {bridge:CleanupBridge,streams:Option<(omni_native_runtime::cuda_stream::CudaStreams,Vec<u32>)>}
impl NativeCleanup {
    pub(crate) fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        let effects = self.bridge.execution_contract();
        // Stream TLS is captured through the original Python owner-loop
        // dispatcher. A native MM bridge does not hide that reachable effect.
        if self.streams.is_some() {
            effects.union(omni_native_runtime::service_abi::ExecutionContract::PYTHON_RUNTIME)
        } else { effects }
    }
    pub(crate) fn from_binding(binding:&Bound<'_,PyAny>)->PyResult<Self> {
        let service=binding.get_item(0)?;let streams=binding.get_item(1)?;
        let bridge=CleanupBridge::new(omni_native_runtime::bindings::service_abi::import_capsule(service.downcast()?)?);
        bridge.require_native_framework("batch/request cleanup",false).map_err(pyo3::exceptions::PyTypeError::new_err)?;
        Ok(Self {bridge,streams:if streams.is_none(){None}else{
            let (path,devices)=streams.extract::<(String,Vec<u32>)>()?;
            Some((omni_native_runtime::cuda_stream::CudaStreams::load(std::path::Path::new(&path)).map_err(pyo3::exceptions::PyRuntimeError::new_err)?,devices))
        }})
    }
    pub(crate) async fn call_named(&self,name:String,session:Option<String>,phase:&str,cancel:bool,dispatcher:DispatchSender)->Result<()> {
        self.call_command(name,session,phase,cancel,dispatcher).await
    }
    pub(crate) async fn call(&self,request:&crate::protocol::RequestKey,phase:&str,cancel:bool,dispatcher:DispatchSender)->Result<()> {
        self.call_command(request.gc_id().to_owned(),Some(request.session_id().to_owned()),phase,cancel,dispatcher).await
    }
    async fn call_command(&self,name:String,session:Option<String>,phase:&str,cancel:bool,dispatcher:DispatchSender)->Result<()> {
        let command=if phase=="prepare_request_release" {CleanupCommand::Prepare {name,session,cancel}} else {
            let streams=if let Some((streams,devices))=&self.streams {
                let streams=streams.clone();let devices=devices.clone();
                // Run native TLS capture on the original owner loop, not an IO
                // worker. No Python callback or torch.current_stream call.
                dispatcher.call_value(move |py| {
                    use omni_native_runtime::bindings::python::PythonBoundary as _;
                    py.without_gil(||streams.capture(&devices)).map_err(pyo3::exceptions::PyRuntimeError::new_err)
                }).map_err(Error::Runtime)?.await.ok_or_else(||Error::Runtime("CUDA stream boundary stopped".into()))?.map_err(callback_error)?
            } else {std::collections::HashMap::new()};
            match phase {
                "release_tmp_cache"=>CleanupCommand::Release {name,session,streams},
                "finish_request"=>CleanupCommand::Finish {name,session,cancel,streams},
                _=>return Err(Error::Runtime("unknown native cleanup phase".into())),
            }
        };
        self.bridge.call(command).await.map(|_|()).map_err(|e|Error::Runtime(e.to_string()))
    }
}

#[derive(Clone)]
pub(crate) struct RequestInitialization {
    resources: RequestResourceCoordinator,
    shutdown: Option<crate::python_shutdown::AdmissionOwner>,
    pub(crate) client: Option<ClientBridge>,
    native_requests: Option<RequestBinding>,
    pub(crate) cleanup: Option<NativeCleanup>,
    dispatcher: Arc<Mutex<Option<DispatchSender>>>,
}
impl RequestInitialization {
    pub(crate) fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        self.resources.execution_contract().union(self.cleanup_execution_contract())
    }
    pub(crate) fn cleanup_execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        let mut effects = omni_native_runtime::service_abi::ExecutionContract::NATIVE;
        if let Some(client) = &self.client { effects = effects.union(client.execution_contract()); }
        if let Some(cleanup) = &self.cleanup { effects = effects.union(cleanup.execution_contract()); }
        effects
    }
    pub(crate) fn native_only_export(&self) -> Result<Self> {
        self.cleanup_execution_contract().require_native_framework("native request initialization", false)
            .map_err(Error::Runtime)?;
        let mut snapshot = self.clone();
        snapshot.resources = self.resources.native_snapshot()?;
        Ok(snapshot)
    }
    pub(crate) fn native_scope(&self, request: &crate::protocol::RequestKey)
        -> Result<crate::roles::resources::NativeResourceScope> {
        self.resources.native_scope(request)
    }
    pub(crate) fn new(
        resources: RequestResourceCoordinator,
        _leases: Option<RoleLeaseBoundary>,
        shutdown: Option<&crate::python_shutdown::PythonRoleShutdown>,
        memory: Option<&Bound<'_, PyAny>>, lease_factory: Option<Py<PyAny>>,
        lease_cancel: Option<Py<PyAny>>,
        dispatcher: Arc<Mutex<Option<DispatchSender>>>,
    ) -> PyResult<Self> {
        let mut client = None;
        let mut native_requests = None;
        let mut cleanup = None;
        if lease_factory.is_some() || lease_cancel.is_some() {
            return Err(pyo3::exceptions::PyTypeError::new_err("Python session lease callbacks are unsupported; bind request-scoped native Data Flow resources"));
        }
        if let Some(memory) = memory {
            if memory.hasattr("native_cleanup_service")? {
                let binding=memory.call_method0("native_cleanup_service")?;
                if !binding.is_none() {
                    cleanup=Some(NativeCleanup::from_binding(&binding)?);
                }
            }
            if cleanup.is_none() {
                return Err(pyo3::exceptions::PyTypeError::new_err("request cleanup requires a native cleanup service"));
            }
            if memory.hasattr("native_request_service")? {
                let service = memory.call_method0("native_request_service")?;
                if !service.is_none() {
                    let bridge=ClientBridge::new(
                        omni_native_runtime::bindings::service_abi::import_capsule(service.downcast()?)?);
                    // Once-only startup negotiation, outside the GIL. A native
                    // provider that cannot honour the scoped command protocol
                    // must fail explicitly, never silently use by-name fencing.
                    native_requests=Some(memory.py().without_gil(||
                        crate::support::task::block_on(bridge.request_binding()))
                        .map_err(|failure|pyo3::exceptions::PyRuntimeError::new_err(format!("native request control capability: {failure}")))?);
                    client=Some(bridge);
                }
            }
            if client.is_none() {
                return Err(pyo3::exceptions::PyTypeError::new_err("request admission requires a native request service"));
            }
        }
        Ok(Self {resources, shutdown: shutdown.map(|v| v.admission_owner()),
            client, native_requests, cleanup, dispatcher})
    }
    pub(crate) fn with_lease_factory(&self, factory: Option<Py<PyAny>>) -> PyResult<Self> {
        if factory.is_some() {
            return Err(pyo3::exceptions::PyTypeError::new_err("Python session lease callbacks are unsupported; bind request-scoped native Data Flow resources"));
        }
        Ok(self.clone())
    }
    fn dispatcher(&self) -> Result<DispatchSender> {
        self.dispatcher.lock().unwrap().clone()
            .ok_or_else(|| Error::Runtime("resource adapter owner loop is not bound".into()))
    }
    pub(crate) async fn finish_request(&self, request: &crate::protocol::RequestKey, cancelled: bool)->Result<()> {
        if let Some(cleanup)=&self.cleanup {
            return cleanup.call(request,"finish_request",cancelled,self.dispatcher()?).await;
        }
        Ok(())
    }
    pub(super) async fn run(&self, context: Arc<crate::execution::GraphCallContext>) -> Result<()> {
        let _admission = if context.remote {
            self.shutdown.as_ref().map(|owner| owner.enter()).transpose()?
        } else { None };
        self.run_request(&context.request, None).await
    }
    pub(crate) async fn run_request(&self, request: &crate::protocol::RequestKey,
        cancellation: Option<&crate::execution::invocation::CancellationToken>) -> Result<()> {
        self.run_request_observed(request,cancellation,None).await
    }
    pub(crate) async fn run_request_observed(&self, request: &crate::protocol::RequestKey,
        _cancellation: Option<&crate::execution::invocation::CancellationToken>,
        observed:Option<Arc<dyn Fn(RequestScope)->Result<()>+Send+Sync>>) -> Result<()> {
        let diagnostic=crate::observability::first_output::FirstOutput::new("request_init",request);
        self.resources.wait_session_releases(request.session_id()).await?;
        diagnostic.mark("session_releases_done");
        if let Some(binding) = &self.native_requests {
            let scope=binding.begin(request.gc_id(),Some(request.session_id())).await
                .map_err(|failure|Error::Runtime(failure.to_string()))?;
            // Capture the actual receipt before any following provider/lease IO.
            if let Some(observed)=observed {observed(scope)?;}
        } else if self.client.is_some() {
            return Err(Error::Runtime("native request control capability is not bound".into()));
        }
        diagnostic.mark("request_begin_done");
        Ok(())
    }
}
