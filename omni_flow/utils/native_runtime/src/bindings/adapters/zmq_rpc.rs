//! Python startup ownership adapter for the shared native correlated actor.
use crate::bindings::python::PythonBoundary as _;
pub use crate::io::correlated_rpc::RpcHandle;
use crate::io::correlated_rpc::{response, single_response, RpcOwner};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyBytes,
};
pyo3::create_exception!(
    omni_flow.utils.native_runtime,
    NativeRpcUnconfirmed,
    PyRuntimeError
);
#[pyclass(name = "NativeZmqRpc")]
pub struct NativeZmqRpc {
    owner: RpcOwner,
}
impl NativeZmqRpc {
    pub fn handle(&self) -> RpcHandle {
        self.owner.handle()
    }
    pub fn close_owned(&self) -> impl std::future::Future<Output=Result<(),String>>+Send+'static {
        self.owner.close_owned()
    }
}
#[pymethods]
impl NativeZmqRpc {
    #[new]
    #[pyo3(signature=(owner,socket_ptr,fd,addresses,routed=false,peer_ready_timeout_ms=0))]
    fn new(
        py: Python<'_>,
        owner: Py<PyAny>,
        socket_ptr: usize,
        fd: i32,
        addresses: Vec<usize>,
        routed: bool,
        peer_ready_timeout_ms: u64,
    ) -> PyResult<Self> {
        // The SDK transfers the socket and obtains function addresses from its
        // loaded library. The strong reference survives every physical IO join.
        let owner = py
            .without_gil(move || unsafe {
                RpcOwner::from_raw(
                    std::sync::Arc::new(owner),
                    socket_ptr,
                    fd,
                    addresses,
                    routed,
                    peer_ready_timeout_ms,
                )
            })
            .map_err(PyValueError::new_err)?;
        Ok(Self { owner })
    }
    fn request(&self, py: Python<'_>, payload: Vec<u8>) -> PyResult<Py<PyAny>> {
        let result = self
            .owner
            .submit(payload, None)
            .map_err(PyRuntimeError::new_err)?;
        let value = py
            .without_gil(|| crate::task::block_on(single_response(result)))
            .map_err(NativeRpcUnconfirmed::new_err)?;
        Ok(PyBytes::new(py, &value).into_any().unbind())
    }
    fn request_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &crate::bindings::future::NativeCompletionPort,
        payload: Vec<u8>,
    ) -> PyResult<Py<PyAny>> {
        let result = self
            .owner
            .submit(payload, None)
            .map_err(PyRuntimeError::new_err)?;
        crate::bindings::future::bound_owned_future_to_python(
            py,
            event_loop,
            port,
            single_response(result),
            |value, py| Ok(PyBytes::new(py, &value).into_any().unbind()),
            NativeRpcUnconfirmed::new_err,
            || Ok(()),
        )
    }
    fn request_group_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &crate::bindings::future::NativeCompletionPort,
        payload: Vec<u8>,
        participants: Vec<u64>,
    ) -> PyResult<Py<PyAny>> {
        let result = self
            .owner
            .submit(payload, Some(participants))
            .map_err(PyValueError::new_err)?;
        crate::bindings::future::bound_owned_future_to_python(
            py,
            event_loop,
            port,
            response(result),
            |values, py| {
                let rows = pyo3::types::PyList::empty(py);
                for (id, value) in values {
                    rows.append((id, PyBytes::new(py, &value)))?;
                }
                Ok(rows.into_any().unbind())
            },
            NativeRpcUnconfirmed::new_err,
            || Ok(()),
        )
    }
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.owner.close().map_err(PyRuntimeError::new_err)?;
        py.without_gil(|| crate::task::block_on(self.owner.joined()))
            .map_err(NativeRpcUnconfirmed::new_err)
    }
    fn close_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &crate::bindings::future::NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        self.owner.close().map_err(PyRuntimeError::new_err)?;
        crate::bindings::future::bound_owned_future_to_python(
            py,
            event_loop,
            port,
            self.owner.joined(),
            |(), py| Ok(py.None()),
            NativeRpcUnconfirmed::new_err,
            || Ok(()),
        )
    }
}
