//! Only parameter and owned-Future adaptation. Receipt joins are native.
use omni_native_runtime::bindings::future::{bound_owned_future_to_python, NativeCompletionPort};
use pyo3::prelude::*;
use std::sync::Arc;

#[pyclass(name = "NativePrefillLedger")]
pub struct Ledger {
    pub(crate) creation_pid: u32,
    pub(crate) native: Arc<omni_flow_llm_engine::prefill::PrefillLedger>,
}
#[pymethods]
impl Ledger {
    #[new]
    fn new(lease: &Bound<'_, PyAny>, verified: usize) -> PyResult<Self> {
        use omni_flow_data_flow_v2::sdk::forward_owner::Lease;
        let lease = if let Ok(lease) = lease.extract::<PyRef<'_, crate::kv_sequence::KvLease>>() {
            Lease::Kv(lease.inner.clone())
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "prefill ledger requires the original native lease",
            ));
        };
        Ok(Self {
            creation_pid: std::process::id(),
            native: Arc::new(omni_flow_llm_engine::prefill::PrefillLedger::new(
                lease, verified,
            )),
        })
    }
    fn stage_async(
        &self,
        py: Python<'_>,
        operations: Vec<u64>,
        tickets: Vec<String>,
        submitted_end: usize,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        let native = self.native.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move { native.stage(operations, tickets, submitted_end).await },
            |(), py| Ok(py.None()),
            crate::client::error,
            || Ok(()),
        )
    }
    fn finish_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        let native = self.native.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move { native.finish().await },
            |value, py| Ok(value.into_pyobject(py)?.into_any().unbind()),
            |error| crate::client::error_ref(&error),
            || Ok(()),
        )
    }
}
