//! Startup-only ownership transfer and builtin byte/FD projections. Socket IO
//! and its ServiceV2 response capability never invoke a Python callback.
use crate::{
    bindings::python::PythonBoundary as _,
    io::scheduler_transport::{Kind, Transport},
};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyBytes, PyCapsule},
};
use std::sync::Arc;
#[pyclass(name = "NativeSchedulerSocket", frozen)]
pub struct NativeSchedulerSocket {
    transport: Transport,
    thread: std::thread::ThreadId,
    pid: u32,
}
impl NativeSchedulerSocket {
    pub fn handle(&self) -> crate::io::scheduler_transport::Handle {
        self.transport.handle()
    }
    pub fn checked_handle(&self) -> PyResult<crate::io::scheduler_transport::Handle> {
        self.check()?;
        Ok(self.handle())
    }
    fn check(&self) -> PyResult<()> {
        if self.pid != std::process::id() || self.thread != std::thread::current().id() {
            Err(PyRuntimeError::new_err(
                "scheduler socket belongs to its original thread/process",
            ))
        } else {
            Ok(())
        }
    }
}
#[pymethods]
impl NativeSchedulerSocket {
    #[new]
    fn new(
        py: Python<'_>,
        owner: Py<PyAny>,
        socket_ptr: usize,
        fd: i32,
        addresses: Vec<usize>,
        duplex: bool,
    ) -> PyResult<Self> {
        let transport = py
            .without_gil(|| unsafe {
                Transport::from_raw(
                    Arc::new(owner),
                    socket_ptr,
                    fd,
                    addresses,
                    if duplex { Kind::Dealer } else { Kind::Push },
                )
            })
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            transport,
            thread: std::thread::current().id(),
            pid: std::process::id(),
        })
    }
    fn sender_service<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        self.check()?;
        let service = crate::scheduler_transport::export_socket(self.handle());
        PyCapsule::new_with_destructor(
            py,
            service,
            Some(crate::service_abi::CAPSULE_NAME.to_owned()),
            |service, _| drop(service),
        )
    }
    fn fileno(&self) -> PyResult<i32> {
        self.check()?;
        self.handle().fileno().map_err(PyRuntimeError::new_err)
    }
    #[getter]
    fn pending(&self) -> PyResult<bool> {
        self.check()?;
        self.handle().pending().map_err(PyRuntimeError::new_err)
    }
    fn drain(&self, py: Python<'_>, limit: usize) -> PyResult<Vec<Vec<Py<PyBytes>>>> {
        self.check()?;
        self.handle()
            .drain(limit)
            .map_err(PyRuntimeError::new_err)
            .map(|frames| {
                frames
                    .into_iter()
                    .map(|parts| {
                        parts
                            .into_iter()
                            .map(|bytes| PyBytes::new(py, &bytes).unbind())
                            .collect()
                    })
                    .collect()
            })
    }
    /// SGLang's existing numerical DTO codec may submit its completed bytes.
    /// Framework resource responses bypass Python serialization via ServiceV2.
    #[pyo3(signature=(payload,flags=0))]
    fn send(&self, py: Python<'_>, payload: &[u8], flags: i32) -> PyResult<()> {
        self.check()?;
        if flags != 0 || self.handle().kind() != Kind::Push {
            return Err(PyValueError::new_err(
                "native numerical PUSH requires one complete blocking-acceptance frame",
            ));
        }
        let handle = self.handle();
        let frames = vec![payload.to_vec()];
        py.without_gil(|| crate::task::block_on(handle.send(frames)))
            .map_err(super::zmq_rpc::NativeRpcUnconfirmed::new_err)
    }
    pub fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.check()?;
        let handle = self.handle();
        py.without_gil(|| crate::task::block_on(handle.close_owned()))
            .map_err(super::zmq_rpc::NativeRpcUnconfirmed::new_err)
    }
}
