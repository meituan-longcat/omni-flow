//! Startup-bound references to the ORIGINAL RPC/embedding/transport owners.
//! No additional pending queue, completion state, executor or close authority.
use crate::{
    embedding_control::{NativeEmbeddingControl, NativeEmbeddingEndpoint},
    rpc_completions::NativeRpcCompletions,
    worker_shutdown::NativeWorkerShutdownEndpoint,
};
use omni_native_runtime::bindings::{
    adapters::scheduler_transport::NativeSchedulerSocket,
    async_loop::{native_progress, NativeProgress},
};
use pyo3::{exceptions::PyRuntimeError, prelude::*};

/// Projection of existing owners for both generation and standalone RPC.
/// No additional queue, lifecycle flag, or executor is introduced.
#[pyclass(frozen)]
pub(crate) struct NativeSchedulerRpc {
    completions: Py<NativeRpcCompletions>,
    embedding: Py<NativeEmbeddingControl>,
    numerical: Py<PyAny>,
    sockets: Vec<Py<NativeSchedulerSocket>>,
    progress: NativeProgress,
}
pub(super) struct Binding {
    rpc: Py<NativeSchedulerRpc>,
    endpoint: Py<NativeEmbeddingEndpoint>,
    shutdown: Py<NativeWorkerShutdownEndpoint>,
}
#[pymethods]
impl NativeSchedulerRpc {
    #[new]
    fn new(py:Python<'_>,rpc:&Bound<'_,PyAny>,scheduler:&Bound<'_,PyAny>)->PyResult<Self> {
        let progress=native_progress(&rpc.getattr("loop")?)?;
        let completions=rpc.getattr("completions")?.extract()?;
        let embedding=rpc.getattr("embedding")?.extract()?;
        let numerical=rpc.getattr("_embedding_numerics")?;
        if !numerical.is_callable() {return Err(PyRuntimeError::new_err("embedding numerical implementation is not callable"));}
        let numerical=super::scheduler_binding::weak(py,&numerical)?;
        let channels=scheduler.getattr("ipc_channels")?;
        let mut sockets=Vec::new();
        for socket in [channels.getattr("recv_from_rpc")?,
            channels.getattr("send_to_tokenizer")?.getattr("socket")?,
            channels.getattr("send_to_detokenizer")?.getattr("socket")?] {
            if !socket.is_none() {
                let native:Py<NativeSchedulerSocket>=socket.extract()?;
                native.get().checked_handle()?;
                sockets.push(native);
            }
        }
        Ok(Self {completions,embedding,numerical,sockets,progress})
    }
    fn __bool__(&self,py:Python<'_>)->PyResult<bool> {self.pending(py)}
    fn poll(&self,py:Python<'_>)->PyResult<()> {
        let numerical=super::scheduler_binding::upgrade(py,&self.numerical)?;
        self.embedding.borrow(py).deliver_ready_owned(py,&numerical)?;
        self.completions.borrow(py).deliver_ready_owned(py)
    }
    fn close(&self,py:Python<'_>)->PyResult<()> {
        if self.pending(py)? {return Err(PyRuntimeError::new_err("original RPC owners must drain before scheduler close"));}
        self.completions.borrow(py).close()?;
        self.embedding.borrow(py).close()?;
        for socket in &self.sockets {socket.get().close(py)?;}
        self.progress.close_drained(py)
    }
}
impl NativeSchedulerRpc {
    fn pending(&self,py:Python<'_>)->PyResult<bool> {
        Ok(self.embedding.borrow(py).pending()? || self.completions.borrow(py).pending()?)
    }
}
impl Binding {
    pub(super) fn capture(
        py: Python<'_>, bridge: &Bound<'_, PyAny>, scheduler: &Bound<'_, PyAny>,
        generation_progress: &NativeProgress,
    ) -> PyResult<Self> {
        let rpc = bridge.getattr("rpc")?;
        let native:Py<NativeSchedulerRpc>=rpc.getattr("_native_owner")?.extract()?;
        if !native.get().progress.same_owner(generation_progress) {
            return Err(PyRuntimeError::new_err("generation and RPC must share the original progress owner"));
        }
        let endpoint: Py<NativeEmbeddingEndpoint> = bridge.getattr("handle_embedding_lookup")?.extract()?;
        if !native.get().embedding.borrow(py).owns_endpoint(endpoint.get()) {
            return Err(PyRuntimeError::new_err("embedding endpoint differs from the original RPC owner"));
        }
        let shutdown: Py<NativeWorkerShutdownEndpoint> = bridge.getattr("prepare_native_shutdown")?.extract()?;
        if shutdown.get().operation_contract() != "worker.prepare_shutdown" {
            return Err(PyRuntimeError::new_err("scheduler shutdown binding must be the prepare endpoint"));
        }
        let _=scheduler; // Already validated and captured by the original RPC startup.
        Ok(Self {rpc:native,endpoint,shutdown})
    }
    pub(super) fn pending(&self,py:Python<'_>)->PyResult<bool> {self.rpc.get().pending(py)}
    pub(super) fn poll(&self,py:Python<'_>)->PyResult<()> {self.rpc.get().poll(py)}
    pub(super) fn close(&self,py:Python<'_>)->PyResult<()> {self.rpc.get().close(py)}
    pub(super) fn shutdown_started(&self) -> bool { self.shutdown.get().started_owned() }
    pub(super) fn embedding(&self, py: Python<'_>, request: Py<PyAny>) -> PyResult<()> {
        self.endpoint.get().submit_owned(py, request)
    }
}
