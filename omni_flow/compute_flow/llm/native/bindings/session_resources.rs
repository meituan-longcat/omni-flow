//! Compute residency keeps an ordinary MM request alive between activations.
//! The registry holds handles only; MM remains the physical ownership authority.
use crate::client::{error, Client};
use omni_flow_data_flow_v2::{
    sdk::RpcClient,
    types::{DataFlowError, Result},
};
use omni_native_runtime::bindings::adapters::zmq_rpc::NativeZmqRpc;
use omni_native_runtime::bindings::future::{bound_owned_future_to_python, NativeCompletionPort};
use omni_native_runtime::bindings::python::PythonBoundary as _;
use pyo3::prelude::*;
use std::sync::Arc;

type Retirement = omni_flow_llm_engine::retirement::Retirement;
type WriterRetirement = omni_flow_llm_engine::retirement::WriterRetirement;
/// A shared handle to the original registration, also retained by the compute
/// span before the async registration can be cancelled.
#[pyclass(name = "NativeWriterRetirement")]
#[derive(Clone)]
pub(crate) struct WriterCompletion {
    pub(crate) native: Retirement,
}
#[pymethods]
impl WriterCompletion {
    #[staticmethod]
    #[pyo3(signature=(rpc,guard,participants=None))]
    fn for_writer(
        py: Python<'_>,
        rpc: &NativeZmqRpc,
        guard: &crate::forward_handoff::ProducerGuard,
        participants: Option<Vec<u64>>,
    ) -> PyResult<Self> {
        let rpc = rpc.handle();
        let guard = guard.native_handle();
        py.without_gil(|| Retirement::for_writer(rpc, participants, guard))
            .map(|native| Self { native })
            .map_err(error)
    }
    #[new]
    #[pyo3(signature=(rpc,payload,guard=None,release_payload=None,participants=None))]
    fn new(
        rpc: &NativeZmqRpc,
        payload: Vec<u8>,
        guard: Option<&crate::forward_handoff::ProducerGuard>,
        release_payload: Option<Vec<u8>>,
        participants: Option<Vec<u64>>,
    ) -> PyResult<Self> {
        let writer = match (guard, release_payload) {
            (None, None) => None,
            (Some(guard), Some(release_payload)) => Some(WriterRetirement {
                guard: guard.native_handle(),
                release_payload,
            }),
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "writer guard and release payload must be registered together",
                ))
            }
        };
        Ok(Self {
            native: Retirement::new(rpc.handle(), participants, payload, writer).map_err(error)?,
        })
    }
    #[pyo3(signature=(event_loop,port,cancel=false))]
    fn complete_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
        cancel: bool,
    ) -> PyResult<Py<PyAny>> {
        let owner = self.native.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move { owner.complete_writer(cancel).await },
            |(), py| Ok(py.None()),
            error,
            || Ok(()),
        )
    }
}
use crate::compute_generate_production::SessionFinalizer as Finalizer;
/// Typed projections of original MM leases. Sessions remains the sole compute
/// residency owner; this enum contains no allocation or lifetime registry.
#[derive(Clone)]
pub(crate) enum ResidentLease {
    Kv {lease:Arc<omni_flow_data_flow_v2::sdk::kv_sequence::KvLease>,
        config:omni_flow_data_flow_v2::sdk::sequence::NativeKvConfig,
        page_size:usize,serving:(u64,u64)},
}
impl ResidentLease {
    pub(crate) fn kv_lease(&self)->Arc<omni_flow_data_flow_v2::sdk::kv_sequence::KvLease> {
        let Self::Kv {lease,..}=self;
        lease.clone()
    }
    pub(crate) fn forward(&self)->omni_flow_data_flow_v2::sdk::forward_owner::Lease {
        use omni_flow_data_flow_v2::sdk::forward_owner::Lease;
        let Self::Kv {lease,..}=self;
        Lease::Kv(lease.clone())
    }
}
pub(crate) type NativeSessions = omni_flow_llm_engine::sessions::Sessions<ResidentLease, Finalizer>;
type NativeCheckpoint =
    omni_flow_llm_engine::sessions::CheckpointActivation<ResidentLease, Finalizer>;
#[pyclass(name = "NativeComputeSessions")]
#[derive(Clone)]
pub(crate) struct Sessions {
    native: NativeSessions,
}
#[pyclass(name = "NativeCheckpointActivation", frozen)]
#[derive(Clone)]
pub(crate) struct CheckpointActivation {
    native: NativeCheckpoint,
}
impl CheckpointActivation {
    pub(crate) async fn finish_owned(&self) -> Result<()> {
        self.native.finish_owned().await
    }
}
#[pymethods]
impl CheckpointActivation {
    fn finish_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        let owner = self.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move { owner.finish_owned().await },
            |(), py| Ok(py.None()),
            error,
            || Ok(()),
        )
    }
}
#[derive(Clone)]
pub(crate) struct WeakSessions(
    omni_flow_llm_engine::sessions::WeakSessions<ResidentLease, Finalizer>,
);
impl WeakSessions {
    pub(crate) fn upgrade(&self) -> Option<Sessions> {
        self.0.upgrade().map(|native| Sessions { native })
    }
}
impl Sessions {
    pub(crate) fn from_native(client:Arc<RpcClient>,idle:f64,initial:f64,growth:f64)->Result<Self> {
        Ok(Self {native:NativeSessions::new(client,idle,initial,growth)?})
    }
    pub(crate) async fn register_writer(
        &self,
        session: String,
        gc: String,
        retirement: Retirement,
    ) -> Result<Retirement> {
        self.native.add_retirement(session, gc, retirement).await
    }
    pub(crate) fn same_owner(&self,other:&Self)->bool {self.native.same_owner(&other.native)}
    pub(crate) fn core(&self) -> &NativeSessions {
        &self.native
    }
    pub(crate) fn downgrade(&self) -> WeakSessions {
        WeakSessions(self.native.downgrade())
    }
    pub(crate) async fn signal(&self, session: &str, gc: &str) -> Result<bool> {
        self.core().signal(session, gc).await
    }
    pub(crate) async fn begin(&self, session: &str, gc: &str) -> Result<u64> {
        self.core().begin(session, gc).await
    }
    pub(crate) async fn service_id(
        &self,
        session: &str,
        request: u64,
        service: &str,
    ) -> Result<String> {
        self.core().service_id(session, request, service).await
    }
    pub(crate) async fn finish(&self, session: &str, gc: &str) -> Result<()> {
        self.core().finish(session, gc).await
    }
    pub(crate) async fn can_preserve_on_cancel(&self, session: &str, gc: &str) -> bool {
        self.core().can_preserve_on_cancel(session, gc).await
    }
    pub(crate) async fn graph_terminal(&self,session:&str,gc:&str)->Result<()> {
        self.core().graph_terminal(session,gc).await
    }
    pub(crate) async fn quiesce_activation(&self,session:&str,gc:&str)->Result<()> {
        self.core().quiesce_activation(session,gc).await
    }
    pub(crate) async fn reset_execution(
        &self,
        session: &str,
        gc: &str,
        truncate_to: Option<usize>,
    ) -> Result<()> {
        self.core().reset_execution(session, gc, truncate_to).await
    }
    pub(crate) async fn release(
        &self,
        session: &str,
        gc: Option<&str>,
        cancel: bool,
    ) -> Result<bool> {
        self.core().release(session, gc, cancel).await
    }

}
#[pymethods]
impl Sessions {
    #[new]
    #[pyo3(signature=(client,idle_timeout_s,initial_allocation_timeout_ms=1000.0,growth_allocation_timeout_ms=0.0))]
    fn new(
        client: &Client,
        idle_timeout_s: f64,
        initial_allocation_timeout_ms: f64,
        growth_allocation_timeout_ms: f64,
    ) -> PyResult<Self> {
        let native = NativeSessions::new(
            client.inner.clone(),
            idle_timeout_s,
            initial_allocation_timeout_ms,
            growth_allocation_timeout_ms,
        )
        .map_err(error)?;
        Ok(Self { native })
    }

    fn reserve_checkpoint_activation_async(
        &self,
        py: Python<'_>,
        session: String,
        gc: String,
        serving_request: u64,
        epoch: u64,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        let owner = self.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move {
                owner
                    .core()
                    .reserve_checkpoint_activation(session, gc, serving_request, epoch)
                    .await
            },
            |activation, py| {
                Ok(Py::new(py, CheckpointActivation { native: activation })?.into_any())
            },
            error,
            || Ok(()),
        )
    }
    #[pyo3(signature=(session,gc,total,budget,allocation_chunk,event_loop,port,history_start=None,checkpoint_activation=None))]
    fn grow_async(
        &self,
        py: Python<'_>,
        session: String,
        gc: String,
        total: usize,
        budget: i64,
        allocation_chunk: usize,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
        history_start: Option<usize>,
        checkpoint_activation: Option<PyRef<'_, CheckpointActivation>>,
    ) -> PyResult<Py<PyAny>> {
        let activation = checkpoint_activation.map(|value| value.native.clone());
        let owner = self.core().clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move {
                owner
                    .grow(
                        session,
                        gc,
                        total,
                        budget,
                        allocation_chunk,
                        history_start,
                        activation,
                    )
                    .await
            },
            |span, py| match span {
                Some(span) => Ok(Py::new(py, crate::kv_sequence::KvLease { inner: span.kv_lease() })?.into_any()),
                None => Ok(py.None()),
            },
            error,
            || Ok(()),
        )
    }
    #[pyo3(signature=(session,gc,tokens,event_loop,port,checkpoint_activation=None))]
    fn allocate_span_async(
        &self,
        py: Python<'_>,
        session: String,
        gc: String,
        tokens: usize,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
        checkpoint_activation: Option<PyRef<'_, CheckpointActivation>>,
    ) -> PyResult<Py<PyAny>> {
        let checkpoint_activation = checkpoint_activation.map(|value| value.clone());
        let owner = self.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move {
                owner
                    .core()
                    .allocate_span(
                        session,
                        gc,
                        tokens,
                        checkpoint_activation.map(|value| value.native),
                    )
                    .await
            },
            |span, py| Ok(Py::new(py, crate::kv_sequence::KvLease { inner: span.kv_lease() })?.into_any()),
            error,
            || Ok(()),
        )
    }
    fn add_retirement_async(
        &self,
        py: Python<'_>,
        session: String,
        gc: String,
        retirement: &WriterCompletion,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        let owner = self.clone();
        let retirement = retirement.native.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move { owner.core().add_retirement(session, gc, retirement).await },
            |native, py| Ok(Py::new(py, WriterCompletion { native })?.into_any()),
            error,
            || Ok(()),
        )
    }
    fn close_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        let owner = self.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move { owner.core().close().await },
            |(), py| Ok(py.None()),
            error,
            || Ok(()),
        )
    }
    /// Canonical request scope for all session-owned resources, including Tmp.
    /// This local query never creates an allocation or a second owner.
    fn request_name(&self, py: Python<'_>, session: &str, gc: &str) -> PyResult<String> {
        py.without_gil(|| {
            omni_native_runtime::task::block_on(self.core().request_name(session, gc))
        })
        .map_err(error)
    }
    fn begin_async(
        &self,
        py: Python<'_>,
        session: String,
        gc: String,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        let owner = self.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move { owner.begin(&session, &gc).await },
            |id, py| Ok(id.into_pyobject(py)?.into_any().unbind()),
            error,
            || Ok(()),
        )
    }
    #[pyo3(signature=(session,gc,event_loop,port,truncate_to=None))]
    fn reset_execution_async(
        &self,
        py: Python<'_>,
        session: String,
        gc: String,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
        truncate_to: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        let owner = self.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move { owner.reset_execution(&session, &gc, truncate_to).await },
            |(), py| Ok(py.None()),
            error,
            || Ok(()),
        )
    }
    fn finish_async(
        &self,
        py: Python<'_>,
        session: String,
        gc: String,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        let owner = self.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move { owner.finish(&session, &gc).await },
            |(), py| Ok(py.None()),
            error,
            || Ok(()),
        )
    }
    fn signal_async(
        &self,
        py: Python<'_>,
        session: String,
        gc: String,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        let owner = self.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move { owner.signal(&session, &gc).await },
            |value, py| Ok(value.into_pyobject(py)?.to_owned().into_any().unbind()),
            error,
            || Ok(()),
        )
    }
    #[pyo3(signature=(session,gc,event_loop,port,cancel=true))]
    fn release_async(
        &self,
        py: Python<'_>,
        session: String,
        gc: Option<String>,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
        cancel: bool,
    ) -> PyResult<Py<PyAny>> {
        let owner = self.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move { owner.release(&session, gc.as_deref(), cancel).await },
            |value, py| Ok(value.into_pyobject(py)?.to_owned().into_any().unbind()),
            error,
            || Ok(()),
        )
    }
}
impl omni_flow_llm_engine::sessions::ResidencyLease for ResidentLease {
    fn uses_client(&self,client:&Arc<RpcClient>)->bool {
        let Self::Kv {lease,..}=self;
        Arc::ptr_eq(&lease.client,client)
    }
    async fn has_allocation(&self)->bool {
        let Self::Kv {lease,..}=self;
        !lease.closed()
    }
    async fn token_capacity(&self)->Result<Option<(usize,usize)>> {
        let Self::Kv {lease,config,page_size,..}=self;
        lease.check()?;
        if lease.is_opaque_allocation() {lease.pool_slots()?;Ok(None)}
        else {
            let total=lease.allocation_assignment()?.position_slots().len();
            let workspace=config.token_workspace_slots(&lease.receipt);
            let resident=total.checked_sub(workspace).ok_or_else(||DataFlowError::Invalid("token workspace exceeds allocated pages".into()))?;
            Ok(Some((*page_size,resident)))
        }
    }
    async fn verify_serving_revision(&self,serving_request:u64,epoch:u64)->Result<()> {
        let Self::Kv {lease,serving,..}=self;
        lease.check()?;
        if *serving!=(serving_request,epoch) {return Err(DataFlowError::Stale("resident serving revision changed".into()));}
        Ok(())
    }
    async fn allocate_empty_span_checkpoint(&self,tokens:usize)->Result<Self> {
        let Self::Kv {lease,config,page_size,serving}=self;
        if tokens==0 || *page_size==0 {return Err(DataFlowError::Invalid("KV span geometry".into()));}
        let span=lease.prepare_extension_async(*page_size,tokens,Some(*serving)).await?;
        Ok(Self::Kv {lease:span,config:config.clone(),page_size:*page_size,serving:*serving})
    }
    fn same_state(&self,other:&Self)->bool {
        let (Self::Kv {lease:left,..},Self::Kv {lease:right,..})=(self,other);
        left.same_allocation(right)
    }
    async fn set_retained(&self,_retained:bool) {}
    async fn close_native(&self)->Result<()> {
        let Self::Kv {lease,..}=self;
        lease.close_async().await.map(|_|())
    }
    async fn retire_private_native(&self)->Result<()> {
        let Self::Kv {lease,..}=self;
        lease.close_async().await.map(|_|())
    }
}
