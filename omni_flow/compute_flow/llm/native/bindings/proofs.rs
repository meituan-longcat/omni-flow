//! Transitional typed handles; the index contains native producers, not Python
//! objects. No Python lookup, import callback, or MM wait occurs inside its lock.
use omni_flow_data_flow_v2::sdk::forward_owner::{Lease, Producer};
use omni_flow_llm_engine::proofs::{ProofIndex, Selection};
use omni_native_runtime::bindings::future::{bound_owned_future_to_python, NativeCompletionPort};
use omni_native_runtime::{bindings::python::PythonBoundary as _, io::StateMutex};
use pyo3::{exceptions::PyTypeError, prelude::*, types::PyTuple};
use std::sync::Arc;
type NativeProducer = Producer;

pub(crate) fn extract_lease(
    value: &Bound<'_, PyAny>,
) -> PyResult<Lease> {
    if let Ok(value) = value.extract::<PyRef<'_, crate::kv_sequence::KvLease>>() {
        Ok(Lease::Kv(value.inner.clone()))
    } else {
        Err(PyTypeError::new_err(
            "forward import requires an original native lease",
        ))
    }
}

fn wrap(py: Python<'_>, value: NativeProducer) -> PyResult<Py<PyAny>> {
    match value {
        Producer::Kv(value) => {
            Ok(Py::new(py, crate::kv_sequence::KvProducer::new(value))?.into_any())
        }
    }
}
#[pyclass(name = "NativeProofSelection")]
pub struct Selected {
    pub(crate) inner: Selection<NativeProducer>,
}
#[pymethods]
impl Selected {
    #[getter]
    fn proofs(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values = self
            .inner
            .proofs()
            .into_iter()
            .map(|proof| wrap(py, proof))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyTuple::new(py, values)?.into_any().unbind())
    }
}
#[pyclass(name = "NativeProofIndex")]
pub struct Index {
    pub(crate) creation_pid: u32,
    pub(crate) inner: Arc<StateMutex<ProofIndex<NativeProducer>>>,
    private: Arc<omni_flow_llm_engine::proofs::PrivateDrain>,
}
#[pymethods]
impl Index {
    #[new]
    fn new() -> Self {
        let inner = Arc::new(StateMutex::new(ProofIndex::default()));
        Self {
            creation_pid: std::process::id(),
            private: Arc::new(omni_flow_llm_engine::proofs::PrivateDrain::new(
                inner.clone(),
            )),
            inner,
        }
    }
    #[pyo3(signature=(*,state,provider,publications,gate,session,event_loop,port,owner=None,provider_owner=None))]
    fn complete_checkpoint_async(
        &self,
        py: Python<'_>,
        state: &crate::sequence_io_state::SequenceIOState,
        provider: &crate::sequence_provider_state::ProviderState,
        publications: &crate::publication::PublicationRegistry,
        gate: &omni_native_runtime::bindings::keyed_gate::KeyedGate,
        session: String,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
        owner: Option<u64>,
        provider_owner: Option<u64>,
    ) -> PyResult<Py<PyAny>> {
        let state = state.clone();
        let provider = provider.clone();
        let publications = publications.clone();
        let gate = gate.clone();
        let private = self.private.clone();
        let index = self.inner.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move {
                let started = std::time::Instant::now();
                {
                    let _lane = gate
                        .lease_native(session.clone(), owner)
                        .await
                        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
                    state
                        .sync_native(session, &provider, &publications, provider_owner)
                        .await?;
                }
                // Preserve the original lock scope: private proof retirement is
                // outside the sequence lane and joins the original retained owner.
                let drain_time = started.elapsed().as_secs_f64();
                let started = std::time::Instant::now();
                let count = index.lock_async().await.len();
                private
                    .finish(false)
                    .await
                    .map_err(|error| crate::client::error_ref(&error))?;
                Ok::<_, PyErr>((drain_time, started.elapsed().as_secs_f64(), count))
            },
            |value, py| Ok(value.into_pyobject(py)?.into_any().unbind()),
            |error| error,
            || Ok(()),
        )
    }
    #[pyo3(signature=(event_loop, port, cancelled=false))]
    fn finish_private_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
        cancelled: bool,
    ) -> PyResult<Py<PyAny>> {
        let owner = self.private.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move { owner.finish(cancelled).await },
            |(), py| Ok(py.None()),
            |error| crate::client::error_ref(&error),
            || Ok(()),
        )
    }
    fn import_records_async(
        &self,
        py: Python<'_>,
        lease: &Bound<'_, PyAny>,
        records: Vec<(String, Option<Vec<u32>>, usize)>,
        submitted_end: usize,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        let lease = extract_lease(lease)?;
        let records = records
            .into_iter()
            .map(
                |(ticket, slots, end)| omni_flow_llm_engine::forward_metadata::Record {
                    ticket,
                    slots,
                    end,
                    replace: false,
                },
            )
            .collect();
        let index = self.inner.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move {
                omni_flow_llm_engine::proofs::import_records(&index, &lease, records, submitted_end)
                    .await
            },
            |(), py| Ok(py.None()),
            crate::client::error,
            || Ok(()),
        )
    }
    fn __len__(&self, py: Python<'_>) -> usize {
        py.without_gil(|| self.inner.lock().len())
    }
    #[getter]
    fn slots(&self, py: Python<'_>) -> Vec<u32> {
        py.without_gil(|| self.inner.lock().slots())
    }

    fn select(&self, py: Python<'_>, slots: Vec<u32>) -> PyResult<Selected> {
        py.without_gil(|| self.inner.lock().select(&slots))
            .map(|inner| Selected { inner })
            .map_err(crate::client::error)
    }
    fn consume(&self, py: Python<'_>, selection: &Selected) -> PyResult<()> {
        let retired = py
            .without_gil(|| self.inner.lock().consume(&selection.inner))
            .map_err(crate::client::error)?;
        drop(retired);
        Ok(())
    }
    fn clear(&self, py: Python<'_>) {
        let retired = py.without_gil(|| self.inner.lock().clear());
        drop(retired);
    }
}
