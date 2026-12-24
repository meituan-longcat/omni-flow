//! Consumer DTO projection only; terminal ownership and transitions are Rust.
use omni_flow_diffusion_v2::terminal::{Error, Terminal};
use parking_lot::Mutex;
use pyo3::{prelude::*, class::gc::{PyVisit, PyTraverseError}};
pyo3::create_exception!(omni_flow_data_flow_v2_native, NativeTerminalError, pyo3::exceptions::PyValueError);
type Request = (String, String, String);

#[pyclass(name="NativeTerminalMailbox", frozen)]
pub struct Mailbox { state: Mutex<Terminal<Request, Py<PyAny>>> }
#[pymethods]
impl Mailbox {
    #[new]
    fn new(request: Request) -> Self { Self { state: Mutex::new(Terminal::new(request)) } }
    #[getter]
    pub(crate) fn event(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.state.lock().value().map(|value| value.clone_ref(py))
    }
    fn matches_request(&self, request: Request) -> bool {
        self.state.lock().matches_request(&request)
    }
    pub(crate) fn publish(&self, request: Request, event: Py<PyAny>) -> PyResult<()> {
        // Drop a rejected Python payload only after releasing the native lock.
        let result = self.state.lock().publish(&request, event);
        result.map_err(|(error, _event)| NativeTerminalError::new_err(match error {
            Error::WrongRequest => "terminal event belongs to a different request",
            Error::AlreadyPublished => "terminal mailbox already contains an event",
        }))
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(value) = self.state.lock().value() { visit.call(value)?; }
        Ok(())
    }
    fn __clear__(&self) {
        let value = self.state.lock().clear_projection();
        drop(value);
    }
}
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Mailbox>()?;
    module.add("NativeTerminalError", module.py().get_type::<NativeTerminalError>())
}
