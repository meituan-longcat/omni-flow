//! Thin Python handles over the native activation admission owner.
use omni_flow_llm_engine::admission::{Admission, AllocationEpoch, Lease, Reservation};
use omni_native_runtime::bindings::{
    future::{bound_future_to_python, bound_owned_future_to_python, NativeCompletionPort},
    python::PythonBoundary as _,
};
use pyo3::prelude::*;
use std::sync::{Arc, Mutex};
/// Startup-only, same-extension binding. There is no Python runtime callback
/// or Rust trait object crossing a cdylib boundary through this value.
#[pyclass(name = "NativeTokenBackend", frozen)]
#[derive(Clone)]
pub struct TokenBackendBinding {
    pub(crate) backend: Arc<dyn omni_flow_llm_engine::TokenBackend>,
    pub(crate) control: omni_flow_llm_engine::control::ControlTransport,
}
#[pyclass(name = "NativeAllocationEpoch")]
pub struct Epoch {
    pid: u32,
    pub(crate) epoch: Arc<AllocationEpoch>,
}
#[pymethods]
impl Epoch {
    fn finish(&self, py: Python<'_>) -> PyResult<()> {
        self.check()?;
        py.without_gil(|| self.epoch.finish());
        Ok(())
    }
}
impl Epoch {
    pub(crate) fn check(&self) -> PyResult<()> {
        if self.pid != std::process::id() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "allocation epoch inherited across fork",
            ));
        }
        Ok(())
    }
}
#[pyclass(name = "NativeGenerateLease")]
pub struct Handle {
    pid: u32,
    lease: Arc<Lease>,
    reservation: Mutex<Option<Reservation>>,
}
impl Handle {
    fn check(&self) -> PyResult<()> {
        if self.pid != std::process::id() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "generate lease inherited across fork",
            ));
        }
        Ok(())
    }
    fn new(reservation: Reservation) -> Self {
        Self {
            pid: std::process::id(),
            lease: reservation.lease.clone(),
            reservation: Mutex::new(Some(reservation)),
        }
    }
}
#[pymethods]
impl Handle {
    fn adopt(&self) -> PyResult<()> {
        self.check()?;
        if let Some(mut reservation) = self.reservation.lock().unwrap().take() {
            reservation.adopt();
        }
        Ok(())
    }
    #[getter]
    fn allocation_started(&self) -> PyResult<bool> {
        self.check()?;
        Ok(self.lease.allocation().is_some_and(|epoch| !epoch.done()))
    }
    #[getter]
    fn cancelled(&self) -> PyResult<bool> {
        self.check()?;
        Ok(self.lease.status().cancelled)
    }
    #[getter]
    fn poisoned(&self) -> PyResult<bool> {
        self.check()?;
        Ok(self.lease.status().poisoned)
    }
    #[getter]
    fn backend_done(&self) -> PyResult<bool> {
        self.check()?;
        Ok(self.lease.status().backend_done)
    }
    #[getter]
    fn framework_release_started(&self) -> PyResult<bool> {
        self.check()?;
        Ok(self.lease.status().framework_started)
    }
    #[getter]
    fn framework_resources_released(&self) -> PyResult<bool> {
        self.check()?;
        Ok(self.lease.status().framework_done)
    }
    #[getter]
    fn released(&self) -> PyResult<bool> {
        self.check()?;
        Ok(self.lease.status().released)
    }
}
#[pyclass(name = "NativeGenerateAdmission")]
pub struct Registry {
    pid:u32,
    owner: Admission,
    transport:Mutex<Option<Arc<omni_flow_llm_engine::TokenEngine>>>,
    framework_release: std::sync::OnceLock<omni_flow_llm_engine::framework_release::FrameworkRelease>,
    telemetry: Arc<omni_flow_llm_engine::generate::GenerateTelemetry>,
}
impl Default for Registry {
    fn default()->Self {Self {pid:std::process::id(),owner:Admission::default(),
        transport:Mutex::new(None),framework_release:Default::default(),
        telemetry:Arc::new(omni_flow_llm_engine::generate::GenerateTelemetry::default())}}
}
impl Registry {
    fn check_process(&self)->std::io::Result<()> {
        if self.pid!=std::process::id() {
            return Err(std::io::Error::other("generate registry inherited across fork"));
        }
        Ok(())
    }
    fn transport(&self)->std::io::Result<Arc<omni_flow_llm_engine::TokenEngine>> {
        self.check_process()?;
        self.transport.lock().unwrap().clone().ok_or_else(||
            std::io::Error::other("generate transport has not been bound"))
    }
    fn bind(&self,input:&str,output:&str,capacity:i32,skip_tokenizer:bool,workers:u32)->std::io::Result<()> {
        self.check_process()?;
        let mut transport=self.transport.lock().unwrap();
        if transport.is_some() {return Err(std::io::Error::new(std::io::ErrorKind::AlreadyExists,
            "generate transport is already bound; create a new registry for a new engine"));}
        // TokenEngine owns bind rollback. Publish only the successfully bound
        // owner, never a partially initialized socket or replacement owner.
        *transport=Some(Arc::new(omni_flow_llm_engine::TokenEngine::bind(input,output,capacity,skip_tokenizer,workers)?));
        Ok(())
    }
    /// Both services retain the exact admission owner. The typed Factory and
    /// TokenEngine stay in this extension; only the service ABI crosses cdylibs.
    pub(crate) fn generate_service<F:omni_flow_llm_engine::graph_service::Factory>(&self,factory:F)
        ->std::io::Result<omni_flow_llm_engine::graph_service::GenerateService<F>> {
        let engine=self.transport()?;
        Ok(omni_flow_llm_engine::graph_service::GenerateService::new(
            omni_flow_llm_engine::generate::GenerateOwner::new(engine,self.owner.clone()),factory))
    }
}
fn transport_error(error:std::io::Error)->PyErr {
    if error.kind()==std::io::ErrorKind::WouldBlock {pyo3::exceptions::PyBlockingIOError::new_err(error.to_string())}
    else {pyo3::exceptions::PyRuntimeError::new_err(error.to_string())}
}
struct DpTokenLoadService {
    budget: omni_flow_llm_engine::dp_token_budget::DpTokenBudget,
}
impl omni_native_runtime::service_abi::Service for DpTokenLoadService {
    fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        omni_native_runtime::service_abi::ExecutionContract::NATIVE
    }
    fn call(&self, _request: Vec<u8>) -> omni_native_runtime::service_abi::ServiceFuture {
        let data = self.budget.load_report_resources_json();
        let reply = serde_json::to_vec(&serde_json::json!({"status": "ok", "data": data}))
            .expect("dp token load response");
        Box::pin(async move { reply })
    }
}

struct GenerateMetricsService {
    telemetry: Arc<omni_flow_llm_engine::generate::GenerateTelemetry>,
}
impl omni_native_runtime::service_abi::Service for GenerateMetricsService {
    fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        omni_native_runtime::service_abi::ExecutionContract::NATIVE
    }
    fn call(&self, request: Vec<u8>) -> omni_native_runtime::service_abi::ServiceFuture {
        let reply = if request.as_slice() == b"digests" {
            let digests = self.telemetry.snapshot_digests();
            serde_json::to_vec(&serde_json::json!({"status": "ok", "data": digests}))
                .expect("generate metric digests response")
        } else {
            let metrics = self.telemetry.snapshot();
            serde_json::to_vec(&serde_json::json!({"status": "ok", "data": metrics}))
                .expect("generate metrics response")
        };
        Box::pin(async move { reply })
    }
}

#[pymethods]
impl Registry {
    #[new]
    fn new() -> Self {
        Self::default()
    }
    /// Startup-only codec adapter; per-request dispatch stays in native generate.
    #[staticmethod]
    fn codec_service<'py>(py:Python<'py>,config:&str,resources:&Bound<'_,pyo3::types::PyCapsule>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        let config=serde_json::from_str(config).map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let resources=omni_flow_data_flow_v2::sdk::output::OutputBridge::new(
            omni_native_runtime::bindings::service_abi::import_capsule(resources)?,"cpu".into());
        let service=omni_flow_llm_engine::emission::CodecService::new(config,resources).map_err(transport_error)?;
        pyo3::types::PyCapsule::new_with_destructor(py,omni_native_runtime::service_abi::ExportedService::new(Arc::new(service)),
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    #[staticmethod]
    fn token_result_service<'py>(py:Python<'py>,config:&str,resources:&Bound<'_,pyo3::types::PyCapsule>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        let config=serde_json::from_str(config).map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let resources=omni_flow_data_flow_v2::sdk::output::OutputBridge::new(
            omni_native_runtime::bindings::service_abi::import_capsule(resources)?,"cpu".into());
        let service=omni_flow_llm_engine::emission::TokenResultService::new(config,resources).map_err(transport_error)?;
        pyo3::types::PyCapsule::new_with_destructor(py,omni_native_runtime::service_abi::ExportedService::new(Arc::new(service)),
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    /// Configure DP-scoped engine token budget for Data-Flow-disabled mode and
    /// export a Control-Flow-compatible `Load` service capsule.
    fn configure_dp_token_budget<'py>(
        &self,
        py: Python<'py>,
        dp_size: usize,
        tokens_per_dp: u64,
    ) -> PyResult<Bound<'py, pyo3::types::PyCapsule>> {
        let budget = omni_flow_llm_engine::dp_token_budget::DpTokenBudget::uniform(
            dp_size,
            tokens_per_dp,
        )
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
        if let Ok(engine) = self.transport() {
            engine.set_dp_token_budget(Some(budget.clone()));
        }
        let service = DpTokenLoadService { budget };
        pyo3::types::PyCapsule::new_with_destructor(
            py,
            omni_native_runtime::service_abi::ExportedService::new(Arc::new(service)),
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service, _| omni_native_runtime::bindings::service_abi::drop_capsule_service(service),
        )
    }

    /// Startup only: bind SGLang's primary endpoints on this generate owner.
    fn bind_transport(&self,py:Python<'_>,scheduler_ingress:&str,tokenizer_output:&str,
        capacity:i32,skip_tokenizer_init:bool,tokenizer_workers:u32)->PyResult<()> {
        py.without_gil(||self.bind(scheduler_ingress,tokenizer_output,capacity,skip_tokenizer_init,tokenizer_workers))
            .map_err(transport_error)
    }
    /// Launcher teardown after graph/model owners have joined their MM fences.
    fn close(&self,py:Python<'_>)->PyResult<()> {
        let engine=self.transport().map_err(transport_error)?;
        py.without_gil(||omni_native_runtime::task::block_on(engine.close())).map_err(transport_error)
    }
    fn shutdown_scheduler(&self,py:Python<'_>)->PyResult<()> {
        let engine=self.transport().map_err(transport_error)?;
        py.without_gil(||omni_native_runtime::task::block_on(engine.shutdown_scheduler())).map_err(transport_error)
    }
    fn close_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        let engine=self.transport().map_err(transport_error)?;
        bound_owned_future_to_python(py,event_loop,port,async move {engine.close().await},
            |(),py|Ok(py.None()),transport_error,||Ok(()))
    }
    /// SDK adaptation only; lookup dispatch, response aggregation and its
    /// physical wait remain on the original Rust transport owner.
    fn embedding_lookup_async(&self,py:Python<'_>,rid:String,input_ids:Vec<Vec<i32>>,
        metadata_json:String,replicas:usize,event_loop:Py<PyAny>,port:&NativeCompletionPort,
    )->PyResult<Py<PyAny>> {
        let engine=self.transport().map_err(transport_error)?;
        bound_owned_future_to_python(py,event_loop,port,async move {
            let replicas=std::num::NonZeroUsize::new(replicas)
                .ok_or_else(||std::io::Error::new(std::io::ErrorKind::InvalidInput,"empty embedding replica roster"))?;
            let metadata=serde_json::from_str(&metadata_json).map_err(std::io::Error::other)?;
            let results=engine.embedding_lookup(rid,input_ids,metadata,replicas)?.join().await?;
            serde_json::to_string(results.first().ok_or_else(||std::io::Error::other("missing embedding response"))?)
                .map_err(std::io::Error::other)
        },|result,py|Ok(result.into_pyobject(py)?.into_any().unbind()),
        |error|if error.kind()==std::io::ErrorKind::InvalidData {
            omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed::new_err(error.to_string())
        } else {transport_error(error)},||Ok(()))
    }
    /// Startup binding only. Cross-extension execution uses the shared byte ABI.
    #[pyo3(signature=(resources, replicas, serving=None))]
    fn embedding_service<'py>(&self,py:Python<'py>,resources:&crate::resources::NativeResources,
        replicas:usize,serving:Option<(u64,u64)>,
    )->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        let replicas=std::num::NonZeroUsize::new(replicas).filter(|n|n.get()<=256)
            .ok_or_else(||pyo3::exceptions::PyValueError::new_err("invalid embedding replica roster"))?;
        let service=crate::compute_generate_production::EmbeddingService {
            transport:self.transport().map_err(transport_error)?,resources:resources.clone(),replicas,serving,
        };
        pyo3::types::PyCapsule::new_with_destructor(py,
            omni_native_runtime::service_abi::ExportedService::new(Arc::new(service)),
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    fn embedding_outputs_async(&self,py:Python<'_>,resources:&crate::resources::NativeResources,
        request_json:String,event_loop:Py<PyAny>,port:&NativeCompletionPort,
    )->PyResult<Py<PyAny>> {
        let transport=self.transport().map_err(transport_error)?;let resources=resources.clone();
        bound_owned_future_to_python(py,event_loop,port,async move {
            let input=serde_json::from_str(&request_json)?;
            let result=crate::compute_generate_production::embedding_outputs(transport,resources,input).await?;
            serde_json::to_string(&result).map_err(omni_flow_data_flow_v2::DataFlowError::from)
        },|value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),crate::client::error,||Ok(()))
    }
    /// Startup-only composition of existing output/embedding services. Every
    /// request uses their original native futures and resource owners.
    #[pyo3(signature=(config_json,output,embedding,verification_provider=None,verification_client=None))]
    fn input_embedding_service<'py>(&self,py:Python<'py>,config_json:&str,
        output:&Bound<'_,pyo3::types::PyCapsule>,embedding:&Bound<'_,pyo3::types::PyCapsule>,
        verification_provider:Option<Bound<'_,PyAny>>,
        verification_client:Option<PyRef<'_,crate::client::Client>>,
    )->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        self.check_process().map_err(transport_error)?;
        if verification_provider.is_some() || verification_client.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err("history_info verification has been removed along with history_info"));
        }
        let config=serde_json::from_str(config_json)
            .map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let service=crate::compute_input_embeddings::InputEmbeddings::new(config,
            omni_native_runtime::bindings::service_abi::import_capsule(output)?,
            omni_native_runtime::bindings::service_abi::import_capsule(embedding)?)
            .map_err(crate::client::error)?;
        pyo3::types::PyCapsule::new_with_destructor(py,
            omni_native_runtime::service_abi::ExportedService::new(Arc::new(service)),
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    /// Explicit preassembled-history contract. Startup only; graph calls use
    /// the service ABI directly and never invoke a Python generate iterator.
    #[pyo3(signature=(client,provider,registry,publications,resources,config_json,rpc,replicas=None,prompt_hook=None,business_hook=None,companion_hook=None,token_backend=None,benchmark_stages=false,rpc_participants=None,rpc_tp_size=1))]
    fn history_generate_service<'py>(&self,py:Python<'py>,client:&crate::client::Client,
        provider:Option<Bound<'_,PyAny>>,registry:&crate::sequence_provider_state::ProviderState,
        publications:&crate::publication::PublicationRegistry,resources:&crate::resources::NativeResources,
        config_json:&str,rpc:Option<&omni_native_runtime::bindings::adapters::zmq_rpc::NativeZmqRpc>,
        replicas:Option<&Bound<'_,pyo3::types::PyDict>>,
        prompt_hook:Option<&Bound<'_,pyo3::types::PyCapsule>>,
        business_hook:Option<&Bound<'_,pyo3::types::PyCapsule>>,
        companion_hook:Option<&Bound<'_,pyo3::types::PyCapsule>>,
        token_backend:Option<&TokenBackendBinding>,benchmark_stages:bool,
        rpc_participants:Option<Vec<u64>>,rpc_tp_size:usize)->PyResult<(Bound<'py,pyo3::types::PyCapsule>,Bound<'py,pyo3::types::PyCapsule>)> {
        self.check_process().map_err(transport_error)?;
        if provider.is_some() || replicas.is_some_and(|r| !r.is_empty()) {
            return Err(pyo3::exceptions::PyValueError::new_err("history_info provider has been removed; pass provider=None and replicas=None"));
        }
        if rpc.is_some_and(|rpc| rpc.handle().is_routed()) && rpc_participants.is_none() {
            return Err(pyo3::exceptions::PyValueError::new_err("routed generate control requires its actual RPC participants"));
        }
        let (generate_owner, control) = match (token_backend, rpc) {
            (Some(binding), None) => {
                if self.transport.lock().unwrap().is_some() {
                    return Err(pyo3::exceptions::PyValueError::new_err("native backend cannot replace an already bound scheduler transport"));
                }
                binding.backend.check_process().map_err(transport_error)?;
                (omni_flow_llm_engine::generate::GenerateOwner::with_telemetry(binding.backend.clone(),self.owner.clone(),self.telemetry.clone()),binding.control.clone())
            },
            (None, Some(rpc)) => (omni_flow_llm_engine::generate::GenerateOwner::with_telemetry(self.transport().map_err(transport_error)?,self.owner.clone(),self.telemetry.clone()),rpc.handle().into()),
            _ => return Err(pyo3::exceptions::PyValueError::new_err("bind exactly one native backend or scheduler RPC")),
        };
        let config=serde_json::from_str(config_json).map_err(|error|pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
        let factory=crate::compute_generate_production::preparation::BackendFactory::new(client.inner.clone(),
            registry.clone(),publications.clone(),resources.clone(),config,control,
            client.streams.get().cloned(),rpc_participants,rpc_tp_size,prompt_hook.map(omni_native_runtime::bindings::service_abi::import_capsule).transpose()?,
            business_hook.map(omni_native_runtime::bindings::service_abi::import_capsule).transpose()?,
            companion_hook.map(omni_native_runtime::bindings::service_abi::import_capsule).transpose()?,
            generate_owner.clone(),
            self.owner.clone()).map_err(crate::client::error)?;
        let (service,cancellation):(Arc<dyn omni_native_runtime::service_abi::Service>,Arc<dyn omni_native_runtime::service_abi::Service>)=if benchmark_stages {
            #[cfg(feature="benchmark")]
            {
                if token_backend.is_none() {return Err(pyo3::exceptions::PyValueError::new_err("stage diagnostics require a native benchmark backend"));}
                let factory=crate::generate_stages::Stages::new(factory).map_err(crate::client::error)?;
                let service=omni_flow_llm_engine::graph_service::GenerateService::new(generate_owner,factory);
                let cancel=Arc::new(service.cancellation_service());(Arc::new(service),cancel)
            }
            #[cfg(not(feature="benchmark"))]
            {return Err(pyo3::exceptions::PyValueError::new_err("stage diagnostics require benchmark build"));}
        }else {
            let service=omni_flow_llm_engine::graph_service::GenerateService::new(generate_owner,factory);
            let cancel=Arc::new(service.cancellation_service());(Arc::new(service),cancel)
        };
        let cancellation=omni_native_runtime::service_abi::ExportedService::new(cancellation);
        let cancellation=pyo3::types::PyCapsule::new_with_destructor(py,cancellation,
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))?;
        let service=omni_native_runtime::service_abi::ExportedService::new(service);
        let forward=pyo3::types::PyCapsule::new_with_destructor(py,service,
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))?;
        Ok((forward,cancellation))
    }
    /// Startup-only native service export. The capsule carries a versioned C
    /// ABI and shares this registry's exact admission owner and release tickets.
    fn release_service<'py>(&self,py:Python<'py>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        self.check_process().map_err(transport_error)?;
        let owner=self.framework_release.get_or_init(||
            omni_flow_llm_engine::framework_release::FrameworkRelease::new(self.owner.clone())).clone();
        let service=omni_native_runtime::service_abi::ExportedService::new(Arc::new(owner));
        pyo3::types::PyCapsule::new_with_destructor(py,service,
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    fn metrics_service<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyCapsule>> {
        self.check_process().map_err(transport_error)?;
        let service = GenerateMetricsService {
            telemetry: self.telemetry.clone(),
        };
        pyo3::types::PyCapsule::new_with_destructor(
            py,
            omni_native_runtime::service_abi::ExportedService::new(Arc::new(service)),
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service, _| omni_native_runtime::bindings::service_abi::drop_capsule_service(service),
        )
    }
    fn try_acquire(
        &self,
        py: Python<'_>,
        session: &str,
        request: &str,
    ) -> PyResult<Option<Handle>> {
        py.without_gil(|| self.owner.try_acquire(session, request))
            .map(|value| value.map(Handle::new))
            .map_err(crate::client::error)
    }
    fn acquire_async(
        &self,
        py: Python<'_>,
        session: String,
        request: String,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        let owner = self.owner.clone();
        // No MM work exists before adoption; cancellation may drop this wait.
        // Reservation RAII also closes the ready-but-unobserved delivery race.
        bound_future_to_python(
            py,
            event_loop,
            port,
            async move { owner.acquire(session, request).await },
            |reservation, py| Ok(Py::new(py, Handle::new(reservation))?.into_any()),
            crate::client::error,
            || Ok(()),
        )
    }
    fn begin_framework_release_async(
        &self,
        py: Python<'_>,
        session: String,
        request: String,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        let owner = self.owner.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move {
                owner
                    .begin_framework_release(&session, &request)
                    .await
                    .map(|lease| lease.is_some_and(|lease| lease.status().poisoned))
            },
            |poisoned, py| Ok(poisoned.into_pyobject(py)?.to_owned().into_any().unbind()),
            crate::client::error,
            || Ok(()),
        )
    }
    fn begin_allocation(&self, py: Python<'_>, lease: &Handle) -> PyResult<Epoch> {
        py.without_gil(|| self.owner.begin_allocation(&lease.lease))
            .map(|epoch| Epoch {
                pid: std::process::id(),
                epoch,
            })
            .map_err(crate::client::error)
    }
    fn current(&self, py: Python<'_>, lease: &Handle) -> PyResult<bool> {
        py.without_gil(|| self.owner.current(&lease.lease))
            .map_err(crate::client::error)
    }
    fn release(&self, py: Python<'_>, lease: &Handle) -> PyResult<bool> {
        py.without_gil(|| self.owner.release(&lease.lease))
            .map_err(crate::client::error)
    }
    fn backend_done(&self, py: Python<'_>, lease: &Handle, defer: bool) -> PyResult<bool> {
        py.without_gil(|| self.owner.backend_done(&lease.lease, defer))
            .map_err(crate::client::error)
    }
    fn framework_done(&self, py: Python<'_>, session: &str, request: &str) -> PyResult<bool> {
        py.without_gil(|| self.owner.framework_done(session, request))
            .map_err(crate::client::error)
    }
    fn cancel(&self, py: Python<'_>, session: &str, request: &str) -> PyResult<()> {
        py.without_gil(|| self.owner.cancel(session, request))
            .map_err(crate::client::error)
    }
    fn poison(&self, py: Python<'_>, lease: &Handle) -> PyResult<()> {
        py.without_gil(|| self.owner.poison(&lease.lease))
            .map_err(crate::client::error)
    }
}

#[cfg(test)]
mod startup_tests {
    use super::*;
    use omni_flow_data_flow_v2::Result;
    use omni_flow_llm_engine::{generate::{Lifecycle,Prepared,Deferred},
        graph_service::{Factory,Start,GraphOutput},output::GenerationFrame,TokenOutput};
    use omni_native_runtime::service_abi::Service;
    use serde_json::{json,Value};
    struct Empty;
    impl Lifecycle for Empty {
        async fn prepare(&self,_:&Arc<Lease>)->Result<Prepared> {Ok(Prepared::Exhausted {request:"r".into()})}
        async fn completed_rows(&self,_:&TokenOutput)->Result<Option<usize>> {Ok(None)}
        async fn consume(&self,_:GenerationFrame)->Result<()> {panic!("empty assembly emitted a token")}
        async fn consume_deferred(&self,_:Deferred)->Result<()> {panic!("empty assembly fabricated prefill")}
        async fn cancel(&self)->Result<()> {Ok(())}
        async fn finish(&self,_:bool)->Result<()> {Ok(())}
    }
    struct Build;
    impl Factory for Build {
        const GROUPED_INPUTS:bool=true;
        type Input=Value;
        type Invocation=Value;
        type Lifecycle=Empty;
        fn capture(&self,_:Value,_:Value,_:Arc<GraphOutput>)->Result<Start<Empty>> {
            Ok(Start {session:"s".into(),request:"r".into(),lifecycle:Arc::new(Empty)})
        }
    }
    fn endpoints(label:&str)->(String,String) {
        let root=std::env::temp_dir().join(format!("generate-startup-{}-{label}",std::process::id()));
        (format!("ipc://{}-in",root.display()),format!("ipc://{}-out",root.display()))
    }
    async fn call(service:&impl Service,protocol:&str,body:Value)->Value {
        serde_json::from_slice(&service.call(serde_json::to_vec(&json!({"protocol":protocol,"body":body})).unwrap()).await).unwrap()
    }
    #[test]
    fn startup_rollback_cannot_replace_a_successfully_bound_owner() {
        let registry=Registry::default();
        let (input,output)=endpoints("rollback");
        assert!(registry.generate_service(Build).is_err());
        assert!(registry.bind(&input,"invalid-endpoint",4,true,1).is_err());
        assert!(registry.transport().is_err());
        registry.bind(&input,&output,4,true,1).unwrap();
        let original=registry.transport().unwrap();
        assert_eq!(registry.bind(&input,&output,4,true,1).unwrap_err().kind(),std::io::ErrorKind::AlreadyExists);
        assert!(Arc::ptr_eq(&original,&registry.transport().unwrap()));
        omni_native_runtime::task::block_on(original.close()).unwrap();
        // A closed service still owns its captured admission and graph handles.
        // Rebinding must never silently redirect those handles to a new engine.
        assert!(registry.bind(&input,&output,4,true,1).is_err());
    }
    #[test]
    fn installed_generate_and_release_services_share_the_exact_admission() {
        let registry=Registry::default();
        let (input,output)=endpoints("services");
        registry.bind(&input,&output,4,true,1).unwrap();
        let generate=registry.generate_service(Build).unwrap();
        let release=registry.framework_release.get_or_init(||
            omni_flow_llm_engine::framework_release::FrameworkRelease::new(registry.owner.clone()));
        omni_native_runtime::task::block_on(async {
            let graph=omni_native_runtime::graph_protocol::PROTOCOL;
            let lifecycle=omni_native_runtime::lifecycle_protocol::PROTOCOL;
            let opened=call(&generate,graph,json!({"command":"open","input":null,"invocation":null})).await;
            let operation=opened["operation"].as_str().expect("native generate started");
            let joined=call(&generate,graph,json!({"command":"join","operation":operation})).await;
            assert_eq!(joined,json!({"response":"joined","error":null}));
            assert!(registry.owner.try_acquire("s","successor").unwrap().is_none(),"graph join is not Tmp release");
            let ready=call(release,lifecycle,json!({"command":"begin","session":"s","request":"r"})).await;
            let ticket=ready["ticket"].as_u64().expect("release must capture generate's original lease");
            let completed=call(release,lifecycle,json!({"command":"complete","ticket":ticket})).await;
            assert_eq!(completed,json!({"response":"completed"}));
            assert!(registry.owner.try_acquire("s","successor").unwrap().is_some());
            assert_eq!(call(&generate,graph,json!({"command":"retire","operation":operation})).await,
                json!({"response":"accepted"}));
            registry.transport().unwrap().close().await.unwrap();
        });
    }
}
