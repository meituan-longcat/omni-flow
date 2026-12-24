//! Close-stage projection of the original SGLang engine and native RPC owner.
//! There is no second admission ledger, completion receipt or process owner.
//! SGLang retains its actual watchdog/SHM/child handles and shutdown method.
use omni_native_runtime::bindings::{
    adapters::zmq_rpc::{NativeRpcUnconfirmed, NativeZmqRpc},
    business::PinnedWorker,
    future::{bound_owned_future_to_python, NativeCompletionPort},
};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyDict,
};
use std::sync::Arc;

struct Binding {
    pid: u32,
    engine: Py<PyAny>,
    rpc: Py<NativeZmqRpc>,
    socket: Py<PyAny>,
    shutdown: Py<PyAny>,
    participants: Option<Vec<u64>>,
    tp_size: usize,
    worker: PinnedWorker,
    // Serialize close attempts only. Completion and retry state remain the
    // original engine flags, actor terminal and SG-owned process handles.
    closing: omni_native_runtime::io::StateMutex<()>,
}
#[pyclass(name = "NativeSglangBackendClose", frozen)]
pub(crate) struct NativeSglangBackendClose {
    binding: Arc<Binding>,
}

fn native_error(error: omni_flow_data_flow_v2::DataFlowError) -> PyErr {
    match error {
        omni_flow_data_flow_v2::DataFlowError::Quarantined(message) => {
            NativeRpcUnconfirmed::new_err(message)
        }
        error => crate::client::error(error),
    }
}
fn flag(value: &Bound<'_, PyAny>, name: &str) -> PyResult<bool> {
    match value.getattr(name) {
        Ok(value) => value.extract(),
        Err(error) if error.is_instance_of::<pyo3::exceptions::PyAttributeError>(value.py()) => {
            Ok(false)
        }
        Err(error) => Err(error),
    }
}
#[pymethods]
impl NativeSglangBackendClose {
    #[new]
    #[pyo3(signature=(engine,rpc,socket,participants=None,tp_size=1))]
    fn new(
        py: Python<'_>,
        engine: Py<PyAny>,
        rpc: Py<NativeZmqRpc>,
        socket: Py<PyAny>,
        participants: Option<Vec<u64>>,
        tp_size: usize,
    ) -> PyResult<Self> {
        // Validate the exact native actor and stage geometry at startup; custom
        // engine shutdown remains the actual bound implementation.
        omni_flow_llm_engine::control::ControlClient::new(
            rpc.borrow(py).handle(),
            participants.clone(),
            tp_size,
        )
        .map_err(native_error)?;
        let transport = engine.bind(py).getattr("_native_rpc_transport")?;
        if !transport.getattr("_actor")?.is(rpc.bind(py))
            || !transport.getattr("_socket")?.is(socket.bind(py))
        {
            return Err(PyValueError::new_err(
                "backend close requires the original engine transport",
            ));
        }
        let shutdown = engine.bind(py).getattr("shutdown")?;
        if !shutdown.is_callable() {
            return Err(PyValueError::new_err("engine shutdown must be callable"));
        }
        Ok(Self {
            binding: Arc::new(Binding {
                pid: std::process::id(),
                shutdown: shutdown.unbind(),
                engine,
                rpc,
                socket,
                participants,
                tp_size,
                worker: PinnedWorker::new()?,
                closing: omni_native_runtime::io::StateMutex::new(()),
            }),
        })
    }

    fn close_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        self.observe_close(py,event_loop,port,false)
    }
    fn close_owned_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        self.observe_close(py,event_loop,port,true)
    }
}
impl NativeSglangBackendClose {
    fn observe_close(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
        defer_cancellation: bool,
    ) -> PyResult<Py<PyAny>> {
        let binding = self.binding.clone();
        if binding.pid != std::process::id() {
            return Err(PyRuntimeError::new_err(
                "engine close inherited across fork",
            ));
        }
        let engine = binding.engine.bind(py);
        let transport = engine.getattr("_native_rpc_transport")?;
        if !transport.is_none()
            && (!transport.getattr("_actor")?.is(binding.rpc.bind(py))
                || !transport.getattr("_socket")?.is(binding.socket.bind(py)))
        {
            return Err(PyValueError::new_err(
                "engine close transport changed after startup",
            ));
        }
        let rpc = binding.rpc.borrow(py).handle();
        // This future is lazy: the actor cannot seal before both worker stages.
        let close = binding.rpc.borrow(py).close_owned();
        let future = async move {
                let _closing = binding.closing.lock_async().await;
                let original = binding.clone();
                let required = binding
                    .worker
                    .call(move |py| {
                        let engine = original.engine.bind(py);
                        let transport = engine.getattr("_native_rpc_transport")?;
                        if !transport.is_none()
                            && (!transport.getattr("_actor")?.is(original.rpc.bind(py))
                                || !transport.getattr("_socket")?.is(original.socket.bind(py)))
                        {
                            return Err(PyValueError::new_err(
                                "engine close transport changed while waiting for its close stage",
                            ));
                        }
                        Ok(flag(engine, "_native_worker_shutdown_required")?
                            && !flag(engine, "_attached")?)
                    })?
                    .await
                    .ok_or_else(|| {
                        NativeRpcUnconfirmed::new_err("engine close admission projection lost")
                    })??;
                if required {
                    let client = omni_flow_llm_engine::control::ControlClient::new(
                        rpc,
                        binding.participants.clone(),
                        binding.tp_size,
                    )
                    .map_err(native_error)?;
                    client
                        .exchange("prepare_native_shutdown", serde_json::Map::new())
                        .await
                        .map_err(native_error)?;
                    client
                        .exchange("close_native_resources", serde_json::Map::new())
                        .await
                        .map_err(native_error)?;
                    // Preserve the original retry boundary: a later transport-close
                    // failure must not submit worker IO again to a sealed actor.
                    let original = binding.clone();
                    binding
                        .worker
                        .call(move |py| {
                            original
                                .engine
                                .bind(py)
                                .setattr("_native_worker_shutdown_required", false)
                        })?
                        .await
                        .ok_or_else(|| {
                            NativeRpcUnconfirmed::new_err(
                                "worker shutdown acknowledgement projection lost",
                            )
                        })??;
                }
                close.await.map_err(NativeRpcUnconfirmed::new_err)?;
                let original = binding.clone();
                binding
                    .worker
                    .call(move |py| {
                        // PyZMQ owns its closed flag and descriptor destructor. Calling
                        // that exact operation after the native join avoids raw-close
                        // double frees; there is no Python close orchestration loop.
                        let options = PyDict::new(py);
                        options.set_item("linger", 0)?;
                        if !original
                            .socket
                            .bind(py)
                            .getattr("closed")?
                            .extract::<bool>()?
                        {
                            original
                                .socket
                                .bind(py)
                                .call_method("close", (), Some(&options))?;
                        }
                        let engine = original.engine.bind(py);
                        engine.setattr("_native_rpc_transport", py.None())?;
                        engine.setattr("send_to_rpc", py.None())?;
                        // This is deliberately the SG-owned implementation, including
                        // custom overrides and its original retryable process handles.
                        original.shutdown.bind(py).call0()?;
                        Ok(())
                    })?
                    .await
                    .ok_or_else(|| {
                        NativeRpcUnconfirmed::new_err("SGLang owned-process shutdown return lost")
                    })?
            };
        if defer_cancellation {
            omni_native_runtime::bindings::future::bound_cancellable_owned_future_to_python(
                py,event_loop,port,future,|(),py|Ok(py.None()),|error:PyErr|error,
                ||Ok(()),Arc::new(||{}))
        } else {
            bound_owned_future_to_python(py,event_loop,port,future,
                |(),py|Ok(py.None()),|error:PyErr|error,||Ok(()))
        }
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeSglangBackendClose>()
}
