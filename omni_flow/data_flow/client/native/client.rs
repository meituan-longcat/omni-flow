//! Python is a tensor/framework adapter; connection ownership, polling,
//! cancellation and matching remain native. No legacy MM import or callback.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use omni_flow_data_flow_v2::{sdk::{RpcClient,RpcLimits},types::DataFlowError};
use pyo3::IntoPyObjectExt;
use pyo3::{prelude::*,exceptions::{PyRuntimeError,PyValueError,PyTimeoutError}};
use serde_json::{Value,json};
use std::{path::Path,sync::Arc,time::Duration};
pyo3::create_exception!(omni_flow_data_flow_v2_native, NativeNotFound, PyRuntimeError);
pyo3::create_exception!(omni_flow_data_flow_v2_native, NativeCapacity, PyRuntimeError);
pyo3::create_exception!(omni_flow_data_flow_v2_native, NativeMetadata, PyRuntimeError);
pyo3::create_exception!(omni_flow_data_flow_v2_native, NativeCancelled, PyRuntimeError);
pyo3::create_exception!(omni_flow_data_flow_v2_native, NativeBusy, PyRuntimeError);
pyo3::create_exception!(omni_flow_data_flow_v2_native, NativeStale, PyRuntimeError);
pyo3::create_exception!(omni_flow_data_flow_v2_native, NativeQuarantined, PyRuntimeError);
pyo3::create_exception!(omni_flow_data_flow_v2_native, NativeOperationFailed, PyRuntimeError);
/// Startup-only identities shared by numerical and resource boundaries.
pub(crate) fn physical_failure_types(py:Python<'_>)->PyResult<omni_native_runtime::bindings::errors::PhysicalFailureTypes> {
    omni_native_runtime::bindings::errors::PhysicalFailureTypes::new(py,
        vec![py.get_type::<NativeQuarantined>().into_any().unbind(),
            py.get_type::<omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed>().into_any().unbind()],
        vec![py.get_type::<NativeCancelled>().into_any().unbind(),
            py.get_type::<NativeOperationFailed>().into_any().unbind()])
}
pub(crate) const NATIVE_IO_CONCURRENCY:usize=4;
pub fn error(e:DataFlowError)->PyErr {error_ref(&e)}
pub fn error_ref(e:&DataFlowError)->PyErr {match e {
    DataFlowError::Io(error) if error.kind()==std::io::ErrorKind::TimedOut=>PyTimeoutError::new_err(error.to_string()),
    DataFlowError::Invalid(s)=>PyValueError::new_err(s.clone()),
    DataFlowError::NotFound(s)=>NativeNotFound::new_err(s.clone()),
    DataFlowError::Capacity(s)|DataFlowError::Exhausted(s)=>NativeCapacity::new_err(s.clone()),
    DataFlowError::Metadata(s)=>NativeMetadata::new_err(s.clone()),
    DataFlowError::Cancelled=>NativeCancelled::new_err("request cancelled"),
    DataFlowError::Busy(s)=>NativeBusy::new_err(s.clone()),
    DataFlowError::Stale(s)=>NativeStale::new_err(s.clone()),
    DataFlowError::OperationFailed(s)=>NativeOperationFailed::new_err(s.clone()),
    DataFlowError::Quarantined(s)=>NativeQuarantined::new_err(s.clone()),
    e=>PyRuntimeError::new_err(e.to_string()),
}}
#[pyclass(name="Client")]
pub struct Client {pub(crate) retained_forwards:Arc<crate::retained_forward::Registry>,pub(crate) inner:Arc<RpcClient>,pub(crate) completions:Arc<crate::completion::Worker>,pub(crate) streams:std::sync::OnceLock<omni_native_runtime::cuda_stream::CudaStreams>}
#[pymethods]
impl Client {
    #[pyo3(signature=(descriptor_json,prompt,tokens,captured,ready,has_hash,source=None,stream=None))]
    fn authorize_checkpoint_frontier(&self,py:Python<'_>,descriptor_json:&str,prompt:usize,
        tokens:Vec<i64>,captured:usize,ready:usize,has_hash:bool,
        source:Option<Py<PyAny>>,stream:Option<u64>)->PyResult<()> {
        crate::checkpoint_staging::authorize(self,py,descriptor_json,prompt,tokens,captured,ready,has_hash,source,stream)
    }

    fn join_checkpoint_staging(&self,py:Python<'_>,command_json:&str)->PyResult<String> {
        crate::checkpoint_staging::join(self,py,command_json)
    }

    fn checkpoint_staging_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,command_json:&str)->PyResult<Py<PyAny>> {
        crate::checkpoint_staging::command(self,py,event_loop,port,command_json)
    }

    fn prepare_checkpoint_restore_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        request:u64,query_json:&str,fields_json:&str)->PyResult<Py<PyAny>> {
        crate::checkpoint::prepare_restore(self,py,event_loop,port,request,query_json,fields_json)
    }
    fn register_checkpoint_storage(&self,py:Python<'_>,request:u64,schema_json:&str)->PyResult<String> {
        if schema_json.len()>1024*1024 {return Err(PyValueError::new_err("checkpoint schema exceeds 1 MiB"));}
        let schema=serde_json::from_str(schema_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        py.without_gil(||omni_flow_data_flow_v2::sdk::checkpoint::register_storage(&self.inner,request,schema))
            .map(|value|value.to_string()).map_err(error)
    }
    fn submit_checkpoint_publication_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        request:u64,publication_json:&str)->PyResult<Py<PyAny>> {
        crate::checkpoint::publish(self,py,event_loop,port,request,publication_json)
    }
    fn finish_checkpoint_writer_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        request:u64,parameter:String,name:String,chain:String)->PyResult<Py<PyAny>> {
        crate::checkpoint::finish_writer(self,py,event_loop,port,request,parameter,name,chain)
    }
    fn wait_checkpoint_publication_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        request:u64,operation:u64)->PyResult<Py<PyAny>> {
        crate::checkpoint::wait_publication(self,py,event_loop,port,request,operation)
    }
    fn write_checkpoint_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        request:u64,end:u64,fields_json:&str,sources:Vec<(Py<PyAny>,Option<u64>)>)->PyResult<Py<PyAny>> {
        crate::checkpoint::write(self,py,event_loop,port,request,end,fields_json,sources)
    }
    fn read_checkpoint_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        request:u64,query_json:&str)->PyResult<Py<PyAny>> {
        crate::checkpoint::read(self,py,event_loop,port,request,query_json)
    }
    #[pyo3(signature=(participant,phase,ordinal=None,ticket_json=None,output_capability_json=None))]
    fn submit_embedding_preparation(&self,py:Python<'_>,participant:u32,phase:u32,ordinal:Option<u32>,ticket_json:Option<&str>,output_capability_json:Option<&str>)->PyResult<Py<PyAny>> {
        crate::serving_computation::submit_embedding(self,py,ticket_json,participant,phase,ordinal,output_capability_json)
    }
    fn begin_serving_computation_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64,serving_request:u64,epoch:u64,phases:u32)->PyResult<Py<PyAny>> {
        crate::serving_computation::begin(self,py,event_loop,port,request,serving_request,epoch,phases)
    }
    #[pyo3(signature=(ticket_json,participant,phase,ordinal=None))]
    fn submit_claim_serving_computation(&self,py:Python<'_>,ticket_json:&str,participant:u32,phase:u32,ordinal:Option<u32>)->PyResult<Py<PyAny>> {
        crate::serving_computation::submit_claim(self,py,ticket_json,participant,phase,ordinal)
    }
    #[pyo3(signature=(event_loop,port,ticket_json,participant,phase,ordinal=None))]
    fn claim_serving_computation_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,ticket_json:&str,participant:u32,phase:u32,ordinal:Option<u32>)->PyResult<Py<PyAny>> {
        crate::serving_computation::claim(self,py,event_loop,port,ticket_json,participant,phase,ordinal)
    }

    fn register_serving_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64,declaration_json:&str)->PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        let client=self.inner.clone();let declaration=serde_json::from_str(declaration_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {client.register_serving_async(request,declaration).await},|value,py|value.to_string().into_py_any(py),error,||Ok(()))
    }
    fn admit_serving_operation_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64,operation:u64,serving_request:u64,epoch:u64)->PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {client.admit_serving_operation_async(request,operation,serving_request,epoch).await},|value,py|value.to_string().into_py_any(py),error,||Ok(()))
    }
    fn wait_serving_drained_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64,epoch:u64,update_operation:u64)->PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {client.wait_serving_drained_async(request,epoch,update_operation).await},|value,py|value.to_string().into_py_any(py),error,||Ok(()))
    }
    fn bind_serving_participants_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64,workers_json:&str)->PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        let client=self.inner.clone();let workers=serde_json::from_str(workers_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {client.bind_serving_participants_async(request,workers).await},|value,py|value.to_string().into_py_any(py),error,||Ok(()))
    }
    fn abort_unsubmitted_serving_operation_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64,operation:u64,serving_request:u64,epoch:u64)->PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {client.abort_unsubmitted_serving_operation_async(request,operation,serving_request,epoch).await},|value,py|value.to_string().into_py_any(py),error,||Ok(()))
    }

    /// Dispatch one completed production stage (layer group) to active forward
    /// highest-tier preload subscriptions on the local MM daemon using a
    /// Rust-native owned Future (never wrapping sync calls in Python threads).
    #[pyo3(signature=(event_loop, port, request, stream_id, stage_id, total_stages, pages_json, sources_json, commit=false, abort=false))]
    #[allow(clippy::too_many_arguments)]
    fn notify_staged_preload_wave_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
        request: u64,
        stream_id: u64,
        stage_id: u32,
        total_stages: u32,
        pages_json: &str,
        sources_json: &str,
        commit: bool,
        abort: bool,
    ) -> PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        let pages: Vec<omni_flow_data_flow_v2::global_param::replicas::PageIdentity> =
            serde_json::from_str(pages_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let sources: Vec<Vec<omni_flow_data_flow_v2::global_param::metadata::redis::PublishedReplica>> =
            serde_json::from_str(sources_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let client = self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move {
                client
                    .notify_staged_preload_wave_async(
                        request,
                        stream_id,
                        stage_id,
                        total_stages,
                        commit,
                        abort,
                        &pages,
                        &sources,
                    )
                    .await
            },
            |delivered, py| delivered.into_py_any(py),
            error,
            || Ok(()),
        )
    }
    /// Compact Rust-native owned Future for staged preload waves: passes
    /// `components` and `page_ids` directly without JSON Cartesian expansion.
    #[pyo3(signature=(event_loop, port, request, stream_id, stage_id, total_stages, parameter, revision, schema, components, page_ids, commit=false, abort=false))]
    #[allow(clippy::too_many_arguments)]
    fn notify_staged_preload_wave_compact_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
        request: u64,
        stream_id: u64,
        stage_id: u32,
        total_stages: u32,
        parameter: String,
        revision: String,
        schema: String,
        components: Vec<String>,
        page_ids: Vec<u64>,
        commit: bool,
        abort: bool,
    ) -> PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        let client = self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move {
                client
                    .notify_staged_preload_wave_compact_async(
                        request,
                        stream_id,
                        stage_id,
                        total_stages,
                        commit,
                        abort,
                        &parameter,
                        &revision,
                        &schema,
                        &components,
                        &page_ids,
                    )
                    .await
            },
            |delivered, py| delivered.into_py_any(py),
            error,
            || Ok(()),
        )
    }
    /// Non-blocking fire-and-forget staged preload wave submission for
    /// synchronous GPU forward worker threads (requires NO Python asyncio loop
    /// and NEVER blocks the GPU forward thread).
    ///
    /// When `cuda_ordinal` and `cuda_stream` are provided, records a non-blocking
    /// CUDA stream callback (`record_compute_wait`) on the submitting stream and
    /// awaits GPU kernel completion on the native IO runtime before issuing the
    /// MM RPC so downstream DMA/RDMA never reads half-written KV layers.
    #[pyo3(signature=(request, stream_id, stage_id, total_stages, parameter, revision, schema, components, page_ids, commit=false, abort=false, owner=None, cuda_ordinal=None, cuda_stream=None, mm_device_ordinal=None, page_offset=None, page_valid_tokens=None))]
    #[allow(clippy::too_many_arguments)]
    fn submit_staged_preload_wave_compact(
        &self,
        py: Python<'_>,
        request: u64,
        stream_id: u64,
        stage_id: u32,
        total_stages: u32,
        parameter: String,
        revision: String,
        schema: String,
        components: Vec<String>,
        page_ids: Vec<u64>,
        commit: bool,
        abort: bool,
        owner: Option<(u64, u64)>,
        cuda_ordinal: Option<u32>,
        cuda_stream: Option<u64>,
        mm_device_ordinal: Option<u32>,
        page_offset: Option<usize>,
        page_valid_tokens: Option<Vec<(u64, u32, u32)>>,
    ) -> PyResult<bool> {
        let client = self.inner.clone();
        let owner_override = owner
            .filter(|&(epoch, id)| epoch > 0 && id > 0)
            .map(|(epoch, id)| omni_flow_data_flow_v2::lifecycle::OwnerToken { epoch, id });
        let target_device = mm_device_ordinal.or(cuda_ordinal);
        let valid_tokens = page_valid_tokens.unwrap_or_default();
        py.without_gil(move || {
            // Record the CUDA stream fence synchronously on the calling GPU
            // worker thread (cuStreamAddCallback is non-blocking and captures
            // exact stream order at the moment layer K finished enqueueing).
            let gpu_fence = match (cuda_ordinal, cuda_stream) {
                (Some(ordinal), Some(stream)) if !abort => {
                    match omni_flow_data_flow_v2::memory::record_compute_wait(ordinal, stream) {
                        Ok(waiter) => Some(waiter),
                        Err(_) => return Ok(false),
                    }
                }
                _ => None,
            };
            let submitted = omni_native_runtime::io::submit(async move {
                if let Some(waiter) = gpu_fence {
                    if waiter.await.is_err() {
                        return;
                    }
                }
                let _ = client
                    .notify_staged_preload_wave_compact_for_owner_async(
                        owner_override,
                        request,
                        stream_id,
                        stage_id,
                        total_stages,
                        commit,
                        abort,
                        &parameter,
                        &revision,
                        &schema,
                        &components,
                        &page_ids,
                        target_device,
                        page_offset,
                        &valid_tokens,
                    )
                    .await;
            });
            Ok(submitted.is_ok())
        })
    }
    fn serving_status_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64)->PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {client.serving_status_async(request).await},|value,py|value.to_string().into_py_any(py),error,||Ok(()))
    }
    fn begin_serving_drain_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64,epoch:u64,update_operation:u64)->PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {client.begin_serving_drain_async(request,epoch,update_operation).await},|value,py|value.to_string().into_py_any(py),error,||Ok(()))
    }
    fn abort_serving_drain_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64,epoch:u64,update_operation:u64)->PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {client.abort_serving_drain_async(request,epoch,update_operation).await},|value,py|value.to_string().into_py_any(py),error,||Ok(()))
    }
    fn forward_producer_guard(&self,py:Python<'_>,lease:Py<PyAny>,slots:Vec<u32>,pool:String)->PyResult<crate::forward_handoff::ProducerGuard> {
        self.forward_producer_guard_impl(py,lease,slots,pool)
    }
    fn held_forward_worker(&self, py: Python<'_>, ticket: String, rank: u32) -> PyResult<Option<crate::forward_handoff::WorkerGuard>> {
        py.without_gil(|| self.held_forward_worker_impl(ticket, rank))
    }
    #[pyo3(signature=(authority,ticket,capabilities,pools,*,rank,ordinal,host,sequence_has_history,import_lease,resources=None))]
    fn forward_worker_guard(&self,py:Python<'_>,authority:String,ticket:String,capabilities:String,pools:Vec<String>,rank:u32,ordinal:u32,host:bool,sequence_has_history:bool,import_lease:bool,resources:Option<crate::resources::NativeResources>)->PyResult<crate::forward_handoff::WorkerGuard> {
        py.without_gil(|| self.forward_worker_guard_impl(authority,ticket,capabilities,pools,rank,ordinal,host,sequence_has_history,import_lease,resources.as_ref()))
    }
    #[new]
    #[pyo3(signature=(socket,data_connections=64,control_connections=8,*,max_observations=1024))]
    fn new(py:Python<'_>,socket:String,data_connections:usize,control_connections:usize,max_observations:usize)->PyResult<Self> {
        let limits=RpcLimits {data_connections,control_connections,max_observations,..Default::default()};
        py.without_gil(move||RpcClient::connect(Path::new(&socket),limits)).map(|inner|Self {inner:Arc::new(inner),completions:Arc::default(),streams:Default::default(),retained_forwards:Arc::default()}).map_err(error)
    }
    fn join_workspace_restore(&self,py:Python<'_>,groups:Vec<(String,Vec<crate::grant::TensorSegmentBinding>)>)->PyResult<()> {
        self.join_workspace_restore_impl(py,groups)
    }

    #[pyo3(signature=(event_loop,port,capabilities,ordinal,host,stream,read_only=false))]
    fn prepare_workspace_grants_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,capabilities:&str,ordinal:u32,host:bool,stream:u64,read_only:bool)->PyResult<Py<PyAny>> {
        self.prepare_workspace_grants_async_impl(py,event_loop,port,capabilities,ordinal,host,stream,read_only)
    }
    fn prepare_workspace_grants_batch_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        bindings:Vec<crate::retained_forward::WorkspaceBinding>)->PyResult<Py<PyAny>> {
        self.inner.owner().map_err(error)?;
        let preparations=py.without_gil(||crate::retained_forward::reserve_workspaces(&self.retained_forwards,&self.inner,&self.completions,bindings))?;
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            crate::retained_forward::prepare_workspaces(preparations),|(),py|Ok(py.None()),|e:PyErr|e,||Ok(()))
    }
    /// One submission, independent outcomes. A failed request must not discard
    /// a successful peer's original mapping or skip any in-flight IO fence.
    fn prepare_workspace_grants_outcomes_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        bindings:Vec<crate::retained_forward::WorkspaceBinding>)->PyResult<Py<PyAny>> {
        self.inner.owner().map_err(error)?;
        if bindings.len()>4096 {return Err(PyValueError::new_err("workspace outcome batch bounds"));}
        let preparations=py.without_gil(||bindings.into_iter().map(|binding|
            crate::retained_forward::reserve_workspaces(&self.retained_forwards,&self.inner,&self.completions,vec![binding]))
            .collect::<Vec<_>>());
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {Ok::<_,PyErr>(omni_native_runtime::task::collect_bounded(
                preparations.into_iter().map(|prepared|async move {
                    crate::retained_forward::prepare_workspaces(prepared?).await
                }),std::num::NonZeroUsize::new(NATIVE_IO_CONCURRENCY).unwrap()).await)},
            |outcomes,py|Ok(outcomes.into_iter().map(|outcome|match outcome {
                Ok(())=>py.None(),Err(error)=>error.into_value(py).into_any(),
            }).collect::<Vec<_>>().into_pyobject(py)?.into_any().unbind()),|e:PyErr|e,||Ok(()))
    }
    fn submit_finish_workspace_grants(&self,py:Python<'_>,capabilities:&str)->PyResult<Py<PyAny>> {
        self.submit_finish_workspace_grants_impl(py,capabilities)
    }
    fn finish_workspace_grants_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,capabilities:&str)->PyResult<Py<PyAny>> {
        self.finish_workspace_grants_async_impl(py,event_loop,port,capabilities)
    }
    fn finish_compute_borrows_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        rows:Vec<Py<pyo3::types::PyDict>>)->PyResult<Py<PyAny>> {
        self.finish_compute_borrows_async_impl(py,event_loop,port,rows)
    }
    fn submit_compute_preparations(&self,py:Python<'_>,rows:Vec<Py<pyo3::types::PyDict>>)->PyResult<Vec<Py<PyAny>>> {
        self.submit_compute_preparations_impl(py,rows)
    }
    fn prepare_compute_borrows_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        rows:Vec<Py<pyo3::types::PyDict>>)->PyResult<Py<PyAny>> {
        self.prepare_compute_borrows_async_impl(py,event_loop,port,rows)
    }
    fn prepare_retained_forward_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,capabilities:&str,rank:u32,ordinal:u32,host:bool,stream:u64)->PyResult<Py<PyAny>> {
        self.prepare_retained_forward_async_impl(py,event_loop,port,capabilities,rank,ordinal,host,stream)
    }
    fn finish_retained_forward_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,capabilities:&str,rank:u32)->PyResult<Py<PyAny>> {
        self.finish_retained_forward_async_impl(py,event_loop,port,capabilities,rank)
    }
    fn prepare_workspace_grants(&self,py:Python<'_>,capabilities:&str,ordinal:u32,host:bool,stream:u64)->PyResult<()> {
        self.prepare_workspace_grants_impl(py,capabilities,ordinal,host,stream)
    }
    fn bind_workspace_forward(&self,py:Python<'_>,capability:&str,capabilities:&str,rank:u32)->PyResult<()> {
        self.bind_workspace_forward_impl(py,capability,capabilities,rank)
    }
    fn bind_workspace_compute(&self,py:Python<'_>,capability:&str,payload:Py<PyAny>)->PyResult<()> {
        self.bind_workspace_compute_impl(py,capability,payload)
    }
    fn claim_workspace_forward(&self,py:Python<'_>,capability:&str,ordinal:u32,host:bool,stream:u64)->PyResult<crate::retained_forward::RetainedForwardStep> {
        self.claim_workspace_forward_impl(py,capability,ordinal,host,stream)
    }
    #[pyo3(signature=(capability,ordinal,host,stream,read_only=false))]
    fn claim_workspace_grant(&self,py:Python<'_>,capability:&str,ordinal:u32,host:bool,stream:u64,read_only:bool)->PyResult<crate::retained_forward::PreparedTensorAccess> {
        self.claim_workspace_grant_impl(py,capability,ordinal,host,stream,read_only)
    }
    fn finish_workspace_grants(&self,py:Python<'_>,capabilities:&str)->PyResult<()> {
        self.finish_workspace_grants_impl(py,capabilities)
    }
    fn begin_retained_forward(&self,py:Python<'_>,capabilities:&str,rank:u32,ordinal:u32,host:bool,stream:u64)->PyResult<crate::retained_forward::RetainedForwardStep> {
        self.begin_retained_forward_impl(py,capabilities,rank,ordinal,host,stream)
    }
    fn finish_retained_forward(&self,py:Python<'_>,capabilities:&str,rank:u32)->PyResult<()> {
        self.finish_retained_forward_impl(py,capabilities,rank)
    }
    fn claim_retained_forward(&self,py:Python<'_>,capabilities:&str,rank:u32,ordinal:u32,host:bool,stream:u64)->PyResult<crate::retained_forward::RetainedForwardStep> {
        self.claim_retained_forward_impl(py,capabilities,rank,ordinal,host,stream)
    }
    fn cuda_streams(&self,devices:Vec<u32>)->PyResult<Option<omni_native_runtime::bindings::cuda_stream::Streams>> {
        self.inner.owner().map_err(error)?;
        self.streams.get().map(|reader|reader.project_devices(devices)
            .map(omni_native_runtime::bindings::cuda_stream::Streams::from_reader)
            .map_err(PyValueError::new_err)).transpose()
    }
    fn bind_cuda_streams(&self,streams:&omni_native_runtime::bindings::cuda_stream::Streams)->PyResult<omni_native_runtime::bindings::cuda_stream::Streams> {
        self.inner.owner().map_err(error)?;
        let candidate=streams.reader();let devices=candidate.bound_devices().to_vec();
        // Reject an inherited/invalid candidate BEFORE publishing anything to
        // this Client's immutable OnceLock. Failed first bind must be retryable.
        candidate.project_devices(devices.clone()).map_err(PyValueError::new_err)?;
        let original=self.streams.get_or_init(||candidate.clone());
        if !original.same_provider(&candidate).map_err(PyValueError::new_err)? {
            return Err(PyValueError::new_err("native client CUDA stream provider binding is immutable"));
        }
        original.project_devices(devices).map(omni_native_runtime::bindings::cuda_stream::Streams::from_reader)
            .map_err(PyValueError::new_err)
    }
    #[pyo3(signature=(models,devices=None))]
    fn configure_load_models(&self, models:Vec<(String,String)>,devices:Option<Vec<u32>>)->PyResult<()> {
        self.inner.configure_load_models(models,devices).map_err(error)
    }
    #[cfg(feature="benchmark")]
    #[pyo3(signature=(resources,config_json,page_size,hit_tokens,budget,history_config_json=None,kv_publish=false,device_ordinal=0))]
    fn benchmark_kv(&self, resources:crate::resources::NativeResources, config_json:&str, page_size:usize, hit_tokens:usize, budget:usize,history_config_json:Option<&str>,kv_publish:bool,device_ordinal:u32)->PyResult<crate::benchmark::KvBenchmark> {
        crate::benchmark::KvBenchmark::new(self.inner.clone(),resources,config_json,page_size,hit_tokens,budget,history_config_json,kv_publish,device_ordinal)
    }
    fn export_native_service<'py>(&self, py:Python<'py>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        self.inner.owner().map_err(error)?;
        let service=omni_flow_data_flow_v2::sdk::bridge::export(self.inner.clone());
        pyo3::types::PyCapsule::new_with_destructor(py,service,
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_| omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    /// Cached startup identity only; this does not submit registration or MM IO.
    #[pyo3(signature=(rank,device=None))]
    fn model_slot_member(&self,rank:u32,device:Option<u32>)->PyResult<String> {
        let member=omni_flow_data_flow_v2::service::models::ModelSlotMember {rank,
            mm_endpoint:self.inner.endpoint().map_err(error)?.into(),mm_epoch:self.inner.owner().map_err(error)?.epoch,device};
        serde_json::to_string(&member).map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }
    #[getter]
    fn owner(&self)->PyResult<(u64,u64)> {let owner=self.inner.owner().map_err(error)?;Ok((owner.epoch,owner.id))}
    /// Read-only, default-off process-local observations; no MM RPC or state mutation.
    fn stage_diagnostics_json(&self,py:Python<'_>)->PyResult<String> {
        py.without_gil(|| {
            self.inner.owner()?;
            Ok(omni_flow_data_flow_v2::sdk::history_diagnostics::snapshot().to_string())
        }).map_err(error)
    }
    fn next_id(&self)->PyResult<u64> {self.inner.next_id().map_err(error)}
    fn reserve_operation_ids(&self,count:u64)->PyResult<u64> {self.inner.reserve_operation_ids(count).map_err(error)}
    fn next_request_id(&self)->PyResult<u64> {self.inner.next_request_id().map_err(error)}
    fn blob_store(&self,py:Python<'_>,pool:String,capacity_bytes:usize)->PyResult<crate::blob::NativeBlobStore> {
        crate::blob::new(self,py,pool,capacity_bytes)
    }
    #[pyo3(signature=(name,session=None))]
    fn begin_request(&self,py:Python<'_>,name:&str,session:Option<&str>)->PyResult<u64> {
        py.without_gil(||self.inner.begin_named_request(name,session)).map_err(error)
    }
    #[pyo3(signature=(name,session=None))]
    fn resolve_request(&self,name:&str,session:Option<&str>)->PyResult<u64> {self.inner.resolve_named_request(name,session).map_err(error)}
    #[pyo3(signature=(request,session,service_id))]
    fn activate_session(&self,py:Python<'_>,request:u64,session:&str,service_id:&str)->PyResult<String> {
        py.without_gil(||self.inner.activate_session_service(request,session,service_id)).map(|v|v.to_string()).map_err(error)
    }
    #[pyo3(signature=(request,session,event_loop,port,service_id))]
    fn activate_session_async(&self,py:Python<'_>,request:u64,session:String,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,service_id:String)->PyResult<Py<PyAny>> {
        let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {client.activate_session_async(request,&session,&service_id).await.map(|v|v.to_string())},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    fn session_service(&self,py:Python<'_>,session:&str)->PyResult<String> {
        py.without_gil(||self.inner.session_service(session)).map(|v|v.to_string()).map_err(error)
    }
    fn retire_session_service(&self,py:Python<'_>,request:u64,session:&str,service_id:&str)->PyResult<String> {
        py.without_gil(||self.inner.retire_session_service(request,session,service_id)).map(|v|v.to_string()).map_err(error)
    }
    fn hold_session(&self,py:Python<'_>,request:u64,session:&str,role:&str,ipc:&str)->PyResult<String> {
        py.without_gil(||self.inner.hold_session(request,session,role,ipc)).map(|value|value.to_string()).map_err(error)
    }
    fn hold_session_async(&self,py:Python<'_>,request:u64,session:String,role:String,ipc:String,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {client.hold_session_async(request,&session,&role,&ipc).await.map(|value|value.to_string())},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    #[pyo3(signature=(name,session=None))]
    fn cleanup_request_id(&self,name:&str,session:Option<&str>)->PyResult<Option<u64>> {self.inner.cleanup_named_request_id(name,session).map_err(error)}
    #[pyo3(signature=(name,session=None))]
    fn cancel_named_request(&self,py:Python<'_>,name:&str,session:Option<&str>)->PyResult<String> {
        py.without_gil(||self.inner.cancel_named_request(name,session)).map(|v|v.to_string()).map_err(error)
    }
    #[pyo3(signature=(name,session=None,cancel=false))]
    fn end_request_named(&self,py:Python<'_>,name:&str,session:Option<&str>,cancel:bool)->PyResult<String> {
        py.without_gil(||self.inner.end_named_request(name,session,cancel)).map(|v|v.to_string()).map_err(error)
    }
    #[pyo3(signature=(name,session=None,cancel=false))]
    fn finish_request_named(&self,py:Python<'_>,name:&str,session:Option<&str>,cancel:bool)->PyResult<String> {
        py.without_gil(||self.inner.finish_named_request(name,session,cancel)).map(|v|v.to_string()).map_err(error)
    }
    #[pyo3(signature=(name,event_loop,port,session=None,cancel=false))]
    fn finish_request_named_async(&self,py:Python<'_>,name:String,event_loop:Py<PyAny>,
        port:&omni_native_runtime::bindings::future::NativeCompletionPort,session:Option<String>,cancel:bool)->PyResult<Py<PyAny>> {
        let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {client.finish_named_request_async(&name,session.as_deref(),cancel).await.map(|v|v.to_string())},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    fn resources(&self,py:Python<'_>,pools_json:&str)->PyResult<crate::resources::NativeResources> {py.without_gil(||crate::resources::resources(self,pools_json))}
    fn model_pools(&self,config_json:&str)->PyResult<crate::model::ModelPools> {crate::model::model_pools(self,config_json)}
    fn preload(&self,py:Python<'_>,session:String,request:u64,target_json:&str)->PyResult<crate::sequence::PreloadHandle> {crate::sequence::create_preload(self,py,session,request,target_json)}
    fn preload_async(&self,py:Python<'_>,session:String,request:u64,target_json:&str,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        crate::sequence::create_preload_async(self,py,session,request,target_json,event_loop,port)
    }

    #[pyo3(signature=(config_json,request,intent_json,allow_prefix_miss=false))]
    fn kv_sequence_prepare(&self,py:Python<'_>,config_json:&str,request:u64,intent_json:&str,allow_prefix_miss:bool)->PyResult<crate::kv_sequence::KvLease> {
        crate::kv_sequence::prepare(self,py,config_json,request,intent_json,allow_prefix_miss)
    }
    #[pyo3(signature=(authority_json,stage=0))]
    fn import_kv_forward(&self,authority_json:&str,stage:usize)->PyResult<crate::kv_sequence::KvLease> {crate::kv_sequence::import_forward(self,authority_json,stage)}
    fn import_kv_forward_for_pool(&self,authority_json:&str,pool:&str)->PyResult<crate::kv_sequence::KvLease> {crate::kv_sequence::import_forward_for_pool(self,authority_json,pool)}
    #[pyo3(signature=(config_json,request,intent_json,page_size,allow_prefix_miss=false))]
    fn kv_static_prepare(&self,py:Python<'_>,config_json:&str,request:u64,intent_json:&str,page_size:usize,allow_prefix_miss:bool)->PyResult<crate::kv_sequence::KvStatic> {
        crate::kv_sequence::prepare_static(self,py,config_json,request,intent_json,page_size,allow_prefix_miss)
    }
    #[pyo3(signature=(config_json,request,input_ids,hash_ids,page_size,budget=0,kv_end_len=None))]
    fn kv_input_prepare(&self,py:Python<'_>,config_json:&str,request:u64,input_ids:crate::value::IntegerRows,hash_ids:crate::value::IntegerRows,page_size:usize,budget:usize,kv_end_len:Option<usize>)->PyResult<crate::kv_sequence::KvInput> {
        crate::kv_sequence::prepare_input(self,py,config_json,request,input_ids.0,hash_ids.0,page_size,budget,kv_end_len)
    }
    #[pyo3(signature=(config_json,request,input_ids,hash_ids,page_size,event_loop,port,budget=0,kv_end_len=None,serving_request=None,serving_epoch=None,require_complete=false))]
    fn kv_input_prepare_async(&self,py:Python<'_>,config_json:String,request:u64,input_ids:crate::value::IntegerRows,hash_ids:crate::value::IntegerRows,page_size:usize,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,budget:usize,kv_end_len:Option<usize>,serving_request:Option<u64>,serving_epoch:Option<u64>,require_complete:bool)->PyResult<Py<PyAny>> {
        crate::kv_sequence::prepare_input_async(self,py,config_json,request,input_ids.0,hash_ids.0,page_size,budget,kv_end_len,event_loop,port,serving_request,serving_epoch,require_complete)
    }
    #[pyo3(signature=(config_json,request,input_ids,hash_ids,page_size,event_loop,port,budget=0,kv_end_len=None,serving_request=None,serving_epoch=None,require_complete=false))]
    fn kv_prepare_lease_async(&self,py:Python<'_>,config_json:String,request:u64,input_ids:crate::value::IntegerRows,hash_ids:crate::value::IntegerRows,page_size:usize,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,budget:usize,kv_end_len:Option<usize>,serving_request:Option<u64>,serving_epoch:Option<u64>,require_complete:bool)->PyResult<Py<PyAny>> {
        crate::kv_sequence::prepare_lease_async(self,py,config_json,request,input_ids.0,hash_ids.0,page_size,budget,kv_end_len,event_loop,port,serving_request,serving_epoch,require_complete)
    }
    #[pyo3(signature=(config_json,request,intent_json,page_size,event_loop,port,allow_prefix_miss=false,serving_request=None,serving_epoch=None))]
    fn kv_static_prepare_async(&self,py:Python<'_>,config_json:String,request:u64,intent_json:String,page_size:usize,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,allow_prefix_miss:bool,serving_request:Option<u64>,serving_epoch:Option<u64>)->PyResult<Py<PyAny>> {
        crate::kv_sequence::prepare_static_async(self,py,config_json,request,intent_json,page_size,allow_prefix_miss,event_loop,port,serving_request,serving_epoch)
    }
    #[pyo3(signature=(config_json,request,intent_json,event_loop,port,allow_prefix_miss=false))]
    fn kv_sequence_prepare_async(&self,py:Python<'_>,config_json:String,request:u64,intent_json:String,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,allow_prefix_miss:bool)->PyResult<Py<PyAny>> {
        crate::kv_sequence::prepare_async(self,py,config_json,request,intent_json,allow_prefix_miss,event_loop,port)
    }
    fn kv_serving_prepare_async(&self,py:Python<'_>,config_json:String,request:u64,intent_json:String,serving_request:u64,epoch:u64,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        crate::kv_sequence::prepare_serving_async(self,py,config_json,request,intent_json,serving_request,epoch,event_loop,port)
    }
    fn kv_serving_components_prepare_async(&self,py:Python<'_>,config_json:String,request:u64,intents_json:String,serving_request:u64,epoch:u64,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        crate::kv_sequence::prepare_serving_components_async(self,py,config_json,request,intents_json,serving_request,epoch,event_loop,port)
    }
    #[pyo3(signature=(config_json,request,intents_json,event_loop,port))]
    fn kv_components_prepare_async(&self,py:Python<'_>,config_json:String,request:u64,intents_json:String,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        crate::kv_sequence::prepare_components_async(self,py,config_json,request,intents_json,event_loop,port)
    }
    fn call_json(&self,py:Python<'_>,request:&str)->PyResult<String> {
        let request:Value=serde_json::from_str(request).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let data=py.without_gil(||self.inner.call(request)).map_err(error)?;
        Ok(data.to_string())
    }
    fn call_value_async(&self,py:Python<'_>,request:&Bound<'_,PyAny>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let request=crate::value::capture(request)?;let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {client.call_async(request).await},
            |value,py|Ok(crate::value::project(py,&value)?.unbind()),error,||Ok(()))
    }
    /// All MM wire methods share the same owned, native async exchange.
    /// This future cancellation never implies rollback of a submitted mutation.
    fn call_json_async(&self,py:Python<'_>,request:String,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port, async move {
            let request:Value=serde_json::from_str(&request).map_err(|failure|DataFlowError::Invalid(failure.to_string()))?;
            client.call_async(request).await.map(|data|data.to_string())
        }, |py_value,py| Ok(py_value.into_pyobject(py)?.into_any().unbind()), error, ||Ok(()))
    }
    #[pyo3(signature=(name,event_loop,port,session=None))]
    fn begin_request_async(&self,py:Python<'_>,name:String,event_loop:Py<PyAny>,
        port:&omni_native_runtime::bindings::future::NativeCompletionPort,session:Option<String>)->PyResult<Py<PyAny>> {
        let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {client.begin_named_request_async(&name,session.as_deref()).await},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    #[pyo3(signature=(name,session=None))]
    fn request_is_child(&self,name:&str,session:Option<&str>)->PyResult<bool> {
        self.inner.named_request_is_child(name,session).map_err(error)
    }
    #[pyo3(signature=(name,session=None))]
    fn request_children(&self,name:&str,session:Option<&str>)->PyResult<String> {
        self.inner.named_request_children(name,session).map(|v|v.to_string()).map_err(error)
    }
    #[pyo3(signature=(name,event_loop,port,session=None,cancel=false))]
    fn finish_request_children_async(&self,py:Python<'_>,name:String,event_loop:Py<PyAny>,
        port:&omni_native_runtime::bindings::future::NativeCompletionPort,session:Option<String>,cancel:bool)->PyResult<Py<PyAny>> {
        let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {client.finish_named_children_async(&name,session.as_deref(),cancel).await},
            |(),py|Ok(py.None()),error,||Ok(()))
    }
    #[pyo3(signature=(name,count,event_loop,port,session=None))]
    fn begin_request_children_async(&self,py:Python<'_>,name:String,count:usize,event_loop:Py<PyAny>,
        port:&omni_native_runtime::bindings::future::NativeCompletionPort,session:Option<String>)->PyResult<Py<PyAny>> {
        let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {client.begin_named_children_async(&name,session.as_deref(),count).await.map(|v|v.to_string())},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    #[pyo3(signature=(name,event_loop,port,session=None))]
    fn cancel_named_request_async(&self,py:Python<'_>,name:String,event_loop:Py<PyAny>,
        port:&omni_native_runtime::bindings::future::NativeCompletionPort,session:Option<String>)->PyResult<Py<PyAny>> {
        let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {client.cancel_named_request_async(&name,session.as_deref()).await.map(|v|v.to_string())},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    #[pyo3(signature=(request_json,event_loop,port))]
    fn acquire_request_resources_async(&self,py:Python<'_>,request_json:String,
        event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let client=self.inner.clone();
        let body:serde_json::Value=serde_json::from_str(&request_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {client.acquire_request_resources_async(body).await.map(|v|v.to_string())},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    #[pyo3(signature=(request_json,event_loop,port))]
    fn publish_request_resources_async(&self,py:Python<'_>,request_json:String,
        event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let client=self.inner.clone();
        let body:serde_json::Value=serde_json::from_str(&request_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {client.publish_request_resources_async(body).await.map(|v|v.to_string())},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    #[pyo3(signature=(request_json,event_loop,port))]
    fn release_request_resources_async(&self,py:Python<'_>,request_json:String,
        event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let client=self.inner.clone();
        let body:serde_json::Value=serde_json::from_str(&request_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {client.release_request_resources_async(body).await.map(|v|v.to_string())},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    #[pyo3(signature=(check_history,check_kv,recovery_ns,event_loop,port,tmp_bytes=None))]
    fn check_admission_resources_async(&self,py:Python<'_>,check_history:bool,check_kv:bool,recovery_ns:u64,
        event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,tmp_bytes:Option<usize>)->PyResult<Py<PyAny>> {
        let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {client.check_admission_resources(check_history,check_kv,tmp_bytes,recovery_ns).await},
            |(),py|Ok(py.None()),error,||Ok(()))
    }
    #[pyo3(signature=(name,event_loop,port,session=None,cancel=false,verify_global_integrity=false))]
    fn end_request_named_async(&self,py:Python<'_>,name:String,event_loop:Py<PyAny>,
        port:&omni_native_runtime::bindings::future::NativeCompletionPort,session:Option<String>,cancel:bool,verify_global_integrity:bool)->PyResult<Py<PyAny>> {
        let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {client.end_named_request_with_integrity_async(&name,session.as_deref(),cancel,verify_global_integrity).await.map(|v|v.to_string())},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    fn operation(&self,request:u64,operation:u64)->PyResult<OperationFuture> {
        self.inner.owner().map_err(error)?;
        if request==0 || operation==0 {return Err(PyValueError::new_err("request/operation must be nonzero"));}
        Ok(OperationFuture {pid:std::process::id(),client:self.inner.clone(),request,operation,result:Arc::new(omni_native_runtime::io::StateMutex::new(None))})
    }
    #[pyo3(signature=(request,operation,pool,ordinal=0))]
    fn map_pool(&self,py:Python<'_>,request:u64,operation:u64,pool:String,ordinal:u32)->PyResult<crate::tensor::MappedPool> {
        crate::tensor::map_pool(self,py,request,operation,pool,ordinal)
    }
    /// Startup owner submits a mapping operation and passes its original
    /// capability to one trusted compute rank. No second registration is made.
    #[pyo3(signature=(event_loop,port,capability_json,ordinal=0))]
    fn attach_owned_pool_async(&self,py:Python<'_>,event_loop:Py<PyAny>,
        port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        capability_json:&str,ordinal:u32)->PyResult<Py<PyAny>> {
        let capability:omni_flow_data_flow_v2::service::protocol::PoolAttach=
            serde_json::from_str(capability_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {crate::tensor::attach_pool_owned(client,capability,ordinal).await},
            |mapping,py|Ok(Py::new(py,mapping)?.into_any()),error,||Ok(()))
    }
    #[pyo3(signature=(request,operation,rank=0,component=0,ordinal=0,host=false,read_only=false))]
    fn attach_grant(&self,py:Python<'_>,request:u64,operation:u64,rank:u32,component:u32,ordinal:u32,host:bool,read_only:bool)->PyResult<crate::grant::NativeGrant> {
        crate::grant::attach_grant(self,py,request,operation,rank,component,ordinal,host,read_only)
    }
    #[pyo3(signature=(capability_json,ordinal=0,host=false,read_only=false))]
    fn attach_owned_grant(&self,py:Python<'_>,capability_json:&str,ordinal:u32,host:bool,read_only:bool)->PyResult<crate::grant::NativeGrant> {
        let mut value:Value=serde_json::from_str(capability_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        // Pool is a routing annotation in a rank bundle, never an alternate
        // source of authority. The original MM grant supplies actual backing.
        if let Some(object)=value.as_object_mut() {object.remove("pool");}
        let capability:omni_flow_data_flow_v2::service::protocol::ProducerAttach=serde_json::from_value(value)
            .map_err(|e|PyValueError::new_err(e.to_string()))?;
        crate::grant::attach_owned_grant(self,py,capability.owner,capability.request,capability.operation,
            capability.participant.rank,capability.participant.component,ordinal,host,read_only)
    }
    #[pyo3(signature=(event_loop,port,capability_json,ordinal=0,host=false,read_only=false))]
    fn attach_owned_grant_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        capability_json:&str,ordinal:u32,host:bool,read_only:bool)->PyResult<Py<PyAny>> {
        self.inner.owner().map_err(error)?;
        let mut value:Value=serde_json::from_str(capability_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        if let Some(object)=value.as_object_mut() {object.remove("pool");}
        let attach:omni_flow_data_flow_v2::service::protocol::ProducerAttach=serde_json::from_value(value).map_err(|e|PyValueError::new_err(e.to_string()))?;
        if attach.request==0 || attach.operation==0 {return Err(PyValueError::new_err("request/operation must be nonzero"));}
        let client=self.inner.clone();let completions=self.completions.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {
                let backend=crate::grant::attach_backend_with_client_async(&client,&attach,ordinal,host,read_only).await?;
                Ok::<_,DataFlowError>(crate::grant::from_backend_owned(client,completions,backend,ordinal,host,read_only))
            },|grant,py|Ok(Py::new(py,grant)?.into_any()),error,||Ok(()))
    }
    /// Attach one rank's component grants with bounded native concurrency.
    /// Each returned item is its independent NativeGrant or its own exception;
    /// the caller must drain successful items before propagating any failure.
    #[pyo3(signature=(capabilities_json,rank=None,ordinal=0,host=false,read_only=false))]
    fn attach_owned_grants(&self,py:Python<'_>,capabilities_json:&Bound<'_,PyAny>,rank:Option<u32>,ordinal:u32,host:bool,read_only:bool)->PyResult<Vec<Py<PyAny>>> {
        self.attach_owned_grants_impl(py,capabilities_json,rank,ordinal,host,read_only)
    }
    #[pyo3(signature=(operations,ordinal=0,host=false,attach=true,request_scope=false,parents=None))]
    fn prepare_forward(&self,py:Python<'_>,operations:Vec<crate::forward::ForwardOperation>,ordinal:u32,host:bool,attach:bool,request_scope:bool,parents:Option<Vec<u64>>)->PyResult<Vec<crate::forward::ForwardResult>> {
        self.prepare_forward_impl(py,operations,ordinal,host,attach,request_scope,parents)
    }
    #[pyo3(signature=(event_loop,port,operations,ordinal=0,host=false,attach=true,request_scope=false,parents=None))]
    fn prepare_forward_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        operations:Vec<crate::forward::ForwardOperation>,ordinal:u32,host:bool,attach:bool,request_scope:bool,parents:Option<Vec<u64>>)->PyResult<Py<PyAny>> {
        self.prepare_forward_async_impl(py,event_loop,port,operations,ordinal,host,attach,request_scope,parents)
    }
    #[pyo3(signature=(event_loop,port,operations,parents,serving_request,epoch,ordinal=0,host=false,attach=true))]
    fn prepare_activation_fences_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        operations:Vec<crate::forward::ForwardOperation>,parents:Vec<u64>,serving_request:u64,epoch:u64,ordinal:u32,host:bool,attach:bool)->PyResult<Py<PyAny>> {
        self.prepare_activation_fences_async_impl(py,event_loop,port,operations,parents,serving_request,epoch,ordinal,host,attach)
    }
    fn grant_batch(&self,py:Python<'_>,grants:Vec<Py<crate::grant::NativeGrant>>)->PyResult<crate::grant::NativeGrantBatch> {
        self.inner.owner().map_err(error)?;
        crate::grant::NativeGrantBatch::new(py,grants)
    }
    fn cancel_request(&self,py:Python<'_>,request:u64)->PyResult<String> {self.end_request(py,request,"cancel_request")}
    fn cancel_request_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64)->PyResult<Py<PyAny>> {
        self.end_request_async(py,event_loop,port,request,"cancel_request")
    }
    fn negotiate_capacity(&self,py:Python<'_>,request:u64,name:String,page_size:usize,proposed_page_count:usize,
        expected_member_count:usize,member_id:String)->PyResult<String> {
        let owner=self.inner.owner().map_err(error)?;
        let proposal=json!({"method":"negotiate_capacity","request":{"owner":owner,"request":request,"name":name,"page_size":page_size,
            "proposed_page_count":proposed_page_count,"expected_member_count":expected_member_count,"member_id":member_id}});
        let deadline=std::time::Instant::now()+self.inner.registration_timeout();
        py.without_gil(|| {
            let mut delay=Duration::from_micros(250);
            loop {
                let response=self.inner.call(proposal.clone()).map_err(error)?;
                if response["finalized"]==true {return Ok(response.to_string());}
                if std::time::Instant::now()>=deadline {
                    return Err(error(DataFlowError::Busy(format!(
                        "capacity quorum '{name}' did not finalize within {:?}",
                        self.inner.registration_timeout()
                    ))));
                }
                std::thread::sleep(delay);delay=(delay*2).min(Duration::from_millis(10));
            }
        })
    }
    fn negotiate_capacity_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        request:u64,name:String,page_size:usize,proposed_page_count:usize,
        expected_member_count:usize,member_id:String)->PyResult<Py<PyAny>> {
        let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            let proposal=json!({"method":"negotiate_capacity","request":{"owner":client.owner()?,
                "request":request,"name":name,"page_size":page_size,"proposed_page_count":proposed_page_count,
                "expected_member_count":expected_member_count,"member_id":member_id}});
            let timeout=client.registration_timeout();
            let deadline=std::time::Instant::now()+timeout;
            let mut delay=Duration::from_micros(250);
            loop {
                let response=client.call_async(proposal.clone()).await?;
                if response["finalized"]==true {return Ok::<_,DataFlowError>(response.to_string());}
                if std::time::Instant::now()>=deadline {
                    return Err(DataFlowError::Busy(format!(
                        "capacity quorum '{name}' did not finalize within {timeout:?}"
                    )));
                }
                omni_native_runtime::io::sleep(delay).await?;
                delay=(delay*2).min(Duration::from_millis(10));
            }
        },|value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    fn release_native_readers_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,capabilities:&str)->PyResult<Py<PyAny>> {
        let caps:Vec<omni_flow_data_flow_v2::service::protocol::ProducerAttach>=serde_json::from_str(capabilities)
            .map_err(|error|PyValueError::new_err(error.to_string()))?;
        let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            crate::retained_forward::release_readers(client,caps).await
        },|(),py|Ok(py.None()),error,||Ok(()))
    }
    fn release_request(&self,py:Python<'_>,request:u64)->PyResult<String> {self.end_request(py,request,"release_request")}
    fn release_request_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64)->PyResult<Py<PyAny>> {
        self.end_request_async(py,event_loop,port,request,"release_request")
    }
    fn wait_disconnect_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {client.wait_disconnect_async().await},|value,py|value.into_py_any(py),error,||Ok(()))
    }
    fn close(&self,py:Python<'_>) {py.without_gil(||self.inner.close());}
}
impl Client {
    fn end_request_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,request:u64,operation:&'static str)->PyResult<Py<PyAny>> {
        let client=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {let owner=client.owner()?;client.call_async(json!({"method":"transfer","request":{
                "operation":operation,"owner":owner,"request":request}})).await.map(|value|value.to_string())},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    fn end_request(&self,py:Python<'_>,request:u64,operation:&str)->PyResult<String> {
        let owner=self.inner.owner().map_err(error)?;
        py.without_gil(||self.inner.call(json!({"method":"transfer","request":{"operation":operation,"owner":owner,"request":request}})))
            .map(|value|value.to_string()).map_err(error)
    }
}
#[pyclass]
#[derive(Clone)]
pub struct OperationFuture {pid:u32,client:Arc<RpcClient>,request:u64,operation:u64,result:Arc<omni_native_runtime::io::StateMutex<Option<Value>>>}
impl OperationFuture {
    async fn poll(&self,wait:bool)->Result<Option<Value>,DataFlowError> {
        if self.pid!=std::process::id() {return Err(DataFlowError::Stale("operation observer inherited across fork".into()));}
        let mut cached=if wait {self.result.lock_async().await} else {match self.result.try_lock() {Some(value)=>value,None=>return Ok(None)}};
        if let Some(result)=cached.as_ref() {return Ok(Some(result.clone()));}
        let owner=self.client.owner()?;
        loop {
            let response=if wait {self.client.observe_operations_async(owner,self.request,&[self.operation]).await?}
                else {self.client.call_async(json!({"method":"transfer","request":{"operation":"poll_request","operation_id":self.operation,"owner":owner,"request":self.request}})).await?};
            let operations=response["operations"].as_array().ok_or_else(||DataFlowError::Invalid("operation poll response".into()))?;
            let status=operations.iter().find(|op|op["operation"].as_u64()==Some(self.operation))
                .ok_or_else(||DataFlowError::NotFound("operation in request".into()))?["status"].clone();
            let state=status["state"].as_str().ok_or_else(||DataFlowError::Invalid("operation state".into()))?;
            if matches!(state,"queued"|"waiting_capacity"|"waiting_dependencies"|"running"|"cancel_requested") {
                if wait {continue;} else {return Ok(None);}
            }
            *cached=Some(status.clone());return Ok(Some(status));
        }
    }
    fn completed(value:Value)->PyResult<String> {
        match value["state"].as_str() {
            Some("failed"|"cancelled"|"expired"|"quarantined")=>Err(PyRuntimeError::new_err(value.to_string())),
            _=>Ok(value.to_string()),
        }
    }
    async fn wait_result(self,duration:Option<Duration>)->PyResult<String> {
        let value=omni_native_runtime::io::observe(async move {self.poll(true).await},duration).await
            .map_err(|failure|error(DataFlowError::Io(failure)))?
            .ok_or_else(||PyTimeoutError::new_err("wait ended; native operation remains owned, cancel explicitly"))?
            .map_err(error)?.ok_or_else(||PyRuntimeError::new_err("operation receipt absent"))?;
        Self::completed(value)
    }
    async fn cancel_owned(&self)->Result<(),DataFlowError> {
        let owner=self.client.owner()?;
        self.client.call_async(json!({"method":"transfer","request":{"operation":"cancel_request","owner":owner,"request":self.request}})).await?;Ok(())
    }
}
#[pymethods]
impl OperationFuture {
    fn done(&self,py:Python<'_>)->PyResult<bool> {
        py.without_gil(||omni_native_runtime::task::block_on(self.poll(false))).map(|value|value.is_some()).map_err(error)
    }
    #[pyo3(signature=(timeout=None))]
    fn result(&self,py:Python<'_>,timeout:Option<f64>)->PyResult<String> {
        let duration=timeout.map(Duration::try_from_secs_f64).transpose().map_err(|_|PyValueError::new_err("timeout must be finite/nonnegative"))?;
        let observer=self.clone();
        py.without_gil(||omni_native_runtime::task::block_on(observer.wait_result(duration)))
    }
    #[pyo3(signature=(event_loop,port,timeout=None))]
    fn result_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,timeout:Option<f64>)->PyResult<Py<PyAny>> {
        let duration=timeout.map(Duration::try_from_secs_f64).transpose().map_err(|_|PyValueError::new_err("timeout must be finite/nonnegative"))?;
        let observer=self.clone();
        omni_native_runtime::bindings::future::bound_future_to_python(py,event_loop,port,
            observer.wait_result(duration),|value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),|error|error,||Ok(()))
    }
    fn cancel(&self,py:Python<'_>)->PyResult<()> {
        py.without_gil(||omni_native_runtime::task::block_on(self.cancel_owned())).map_err(error)
    }
    fn cancel_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let observer=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {observer.cancel_owned().await},|(),py|Ok(py.None()),error,||Ok(()))
    }
}
