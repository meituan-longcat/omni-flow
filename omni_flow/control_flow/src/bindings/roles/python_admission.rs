//! Typed SDK admission values; all lease ownership remains in native Rust.
use crate::execution::invocation::CancellationToken;
use crate::roles::service::admission_probe::{AdmissionProbe, ProbeOutcome};
use crate::roles::service::InboundAdmission;
use crate::transport::registry::AdmissionPermit;
use crate::{Error, Result};
use omni_native_runtime::bindings::dispatch::DispatchSender;
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use std::{
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex,
    },
};

#[pyclass(
    name = "NativeInboundTicket",
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonInboundTicket {
    ticket: Mutex<Option<InboundAdmission>>,
}
impl PythonInboundTicket {
    pub(crate) fn new(ticket: InboundAdmission) -> Self {
        Self {
            ticket: Mutex::new(Some(ticket)),
        }
    }
    pub(crate) fn take_permit(&self) -> PyResult<Box<dyn AdmissionPermit>> {
        self.ticket
            .lock()
            .unwrap()
            .take()
            .map(|ticket| Box::new(ticket) as Box<dyn AdmissionPermit>)
            .ok_or_else(|| {
                PyRuntimeError::new_err("inbound admission ticket was already transferred")
            })
    }
}
#[pymethods]
impl PythonInboundTicket {
    fn grant(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let ticket = self.ticket.lock().unwrap();
        let grant = ticket
            .as_ref()
            .and_then(InboundAdmission::grant)
            .ok_or_else(|| {
                PyRuntimeError::new_err(
                    "inbound admission ticket was already transferred or retired",
                )
            })?;
        drop(ticket);
        let result = crate::python_protocol::to_python(py, &grant)?;
        result.bind(py).set_item(
            "request",
            Py::new(
                py,
                crate::python_roles::PythonRequestKey {
                    request: grant.request,
                },
            )?,
        )?;
        Ok(result)
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonInboundTicket>()?;
    Ok(())
}

/// Only the actual async business override crosses Python. Admission retries,
/// capacity ownership and cancellation remain in the native admission owner;
/// the shared dispatcher retains the callback until its physical completion.
pub(crate) struct PythonAdmissionProbe {
    callback: Arc<Py<PyAny>>,
    dispatcher: DispatchSender,
    context: Arc<Py<PyAny>>,
    warning_callback: Option<Arc<Py<PyAny>>>,
    warning_policy: (std::time::Duration, std::time::Duration),
}
fn validate_async_callback(py: Python<'_>, callback: &Bound<'_, PyAny>) -> PyResult<()> {
    if !py.import("omni_flow.utils.native_runtime.callbacks")?
        .getattr("is_async_coroutine_callable")?.call1((callback,))?.is_truthy()? {
        return Err(PyTypeError::new_err("_admit_running_request requires an async business hook"));
    }
    Ok(())
}
impl PythonAdmissionProbe {
    pub(crate) fn for_current_context(&self, py: Python<'_>) -> PyResult<Self> {
        Ok(Self {callback:self.callback.clone(),dispatcher:self.dispatcher.clone(),
            context:Arc::new(py.import("contextvars")?.call_method0("copy_context")?.unbind()),
            warning_callback:self.warning_callback.clone(),warning_policy:self.warning_policy})
    }
    pub(crate) fn new(
        py: Python<'_>, callback: Py<PyAny>, dispatcher: DispatchSender,
        warning_callback: Option<Py<PyAny>>,
        after: std::time::Duration, interval: std::time::Duration,
    ) -> PyResult<Self> {
        validate_async_callback(py, callback.bind(py))?;
        Ok(Self {
            callback: Arc::new(callback), dispatcher,
            context: Arc::new(py.import("contextvars")?.call_method0("copy_context")?.unbind()),
            warning_callback: warning_callback.map(Arc::new),
            warning_policy: (after, interval),
        })
    }
}
fn probe_error(py: Python<'_>, error: PyErr) -> Result<ProbeOutcome> {
    if py
        .import("omni_flow.control_flow.sdk.backpressure")
        .and_then(|module| module.getattr("ResourceBusy"))
        .is_ok_and(|class| error.value(py).is_instance(&class).unwrap_or(false))
    {
        let value = error.value(py);
        let reason = value
            .getattr("reason")
            .and_then(|value| value.extract::<String>())
            .unwrap_or_else(|_| error.to_string());
        let capacity = value
            .getattr("capacity")
            .and_then(|value| crate::python_protocol::from_python(&value))
            .ok()
            .unwrap_or(serde_json::Value::Null);
        return Ok(ProbeOutcome::Busy { reason, capacity });
    }
    Err(crate::python_public_transport::transport_callback_error(
        error,
    ))
}
impl AdmissionProbe for PythonAdmissionProbe {
    fn warning_policy(&self) -> (std::time::Duration, std::time::Duration) {
        self.warning_policy
    }
    fn busy_warning(
        &self, waited: std::time::Duration, reason: &str, capacity: &serde_json::Value,
    ) -> Result<()> {
        let Some(callback) = &self.warning_callback else { return Ok(()); };
        let callback=callback.clone();let context=self.context.clone();
        let reason=reason.to_owned();let capacity=capacity.clone();
        self.dispatcher.call_value(move |py| {
            let capacity=crate::python_protocol::to_python(py,&capacity)?;
            context.bind(py).call_method1("run",(callback.bind(py),reason,capacity,waited.as_secs_f64()*1000.0))?;
            Ok(())
        }).map_err(Error::Runtime)?;
        Ok(())
    }
    fn attempt(
        &self, request: &crate::protocol::RequestKey, cancellation: &CancellationToken,
    ) -> Pin<Box<dyn Future<Output = Result<ProbeOutcome>> + Send>> {
        let callback=self.callback.clone();let context=self.context.clone();
        let request=request.clone();let cancelled=cancellation.clone();
        let dispatched=self.dispatcher.call_async(move |py| {
            // Cancellation before dispatch never enters user code. Mutating a
            // callable's actual __call__ after startup cannot restore a sync
            // compatibility path on the framework event loop.
            if cancelled.is_cancelled() {
                return Err(PyRuntimeError::new_err("request cancelled before admission"));
            }
            validate_async_callback(py,callback.bind(py))?;
            let request=Py::new(py,crate::python_roles::PythonRequestKey {request})?;
            py.import("omni_flow.utils.native_runtime.calls")?
                .call_method1("invoke_on_loop_in_context",(context.bind(py),callback.bind(py),(request,)))
                .map(Bound::unbind)
        }, |py,result| {
            // Return values are intentionally ignored. The native owner adopts
            // only this request's actual current limiter lease.
            match result {Ok(_)=>Ok(ProbeOutcome::Completed),Err(error)=>probe_error(py,error)}
        });
        let dispatched=match dispatched {
            Ok(dispatched)=>dispatched,
            Err(error)=>return Box::pin(async move {Err(Error::Runtime(error))}),
        };
        let signal=dispatched.cancellation.clone();
        let subscription=cancellation.subscribe(Arc::new(move ||signal.cancel()));
        let result=dispatched.cancel_on_drop();
        Box::pin(async move {
            // The observer's cancellation requests task cancellation but does
            // not drop the accepted callback or retire its capacity early.
            let _subscription=subscription;
            result.await.unwrap_or_else(||Err(Error::Runtime("SDK admission callback discarded".into())))
        })
    }
}
