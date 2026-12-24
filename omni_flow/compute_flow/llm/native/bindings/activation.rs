//! Projection of existing native producers; no Python IO or lifecycle callback.
use omni_flow_data_flow_v2::{sdk::forward_owner::Producer, DataFlowError};
use omni_flow_llm_engine::activation::{ActivationCompletion, FenceInput, Preparation};
use omni_native_runtime::bindings::future::{bound_owned_future_to_python, NativeCompletionPort};
use pyo3::prelude::*;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
#[derive(Clone)]
enum CompletionOwner {
    Existing(Arc<ActivationCompletion>),
    Prepared(Arc<Preparation>),
}
impl CompletionOwner {
    async fn finish(&self, cancel: bool) -> Vec<Arc<DataFlowError>> {
        match self {
            Self::Existing(owner) => owner.finish(cancel).await,
            Self::Prepared(owner) => owner.finish(cancel).await,
        }
    }
}
fn errors_to_python(errors: Vec<Arc<DataFlowError>>) -> PyErr {
    omni_native_runtime::bindings::python::with_python(|py| {
        let exceptions = errors
            .into_iter()
            .map(|error| crate::client::error_ref(&error))
            .collect::<Vec<_>>();
        match py
            .import("builtins")
            .and_then(|module| module.getattr("BaseExceptionGroup"))
            .and_then(|class| class.call1(("activation fence operation failed", exceptions)))
        {
            Ok(group) => PyErr::from_value(group),
            Err(error) => error,
        }
    })
}
#[pyclass(name = "NativeActivationCompletion")]
pub struct Completion {
    pid: u32,
    finished: Arc<AtomicBool>,
    completion_gate: Arc<omni_native_runtime::io::StateMutex<()>>,
    inner: CompletionOwner,
    sessions: crate::compute_sessions::Sessions,
    session: String,
    request: String,
    admission: Option<crate::compute_sessions::CheckpointActivation>,
}
#[pymethods]
impl Completion {
    #[new]
    #[pyo3(signature=(producers,sessions,session,request,lease=None,admission=None))]
    fn new(
        producers: Vec<Bound<'_, PyAny>>,
        sessions: &crate::compute_sessions::Sessions,
        session: String,
        request: String,
        lease: Option<Bound<'_, PyAny>>,
        admission: Option<&crate::compute_sessions::CheckpointActivation>,
    ) -> PyResult<Self> {
        let _ = lease;
        let producers = producers
            .into_iter()
            .map(|value| {
                if let Ok(producer) =
                    value.extract::<PyRef<'_, crate::kv_sequence::KvProducer>>()
                {
                    Ok(Producer::Kv(producer.inner.clone()))
                } else {
                    Err(pyo3::exceptions::PyTypeError::new_err(
                        "activation completion requires native producers",
                    ))
                }
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self {
            pid: std::process::id(),
            finished: Arc::new(AtomicBool::new(false)),
            completion_gate: Arc::new(omni_native_runtime::io::StateMutex::new(())),
            inner: CompletionOwner::Existing(Arc::new(ActivationCompletion::new(producers))),
            sessions: sessions.clone(),
            session,
            request,
            admission: admission.cloned(),
        })
    }
    #[staticmethod]
    #[pyo3(signature=(spans,default_pool,sessions,session,request,lease,serving_request,epoch,admission=None))]
    fn for_spans(
        py: Python<'_>,
        spans: Vec<Bound<'_, pyo3::types::PyDict>>,
        default_pool: String,
        sessions: &crate::compute_sessions::Sessions,
        session: String,
        request: String,
        lease: Option<Bound<'_, PyAny>>,
        serving_request: u64,
        epoch: u64,
        admission: Option<&crate::compute_sessions::CheckpointActivation>,
    ) -> PyResult<Self> {
        let _ = lease;
        use omni_native_runtime::bindings::python::PythonBoundary as _;
        let mut inputs = Vec::with_capacity(spans.len());
        for span in spans {
            let required = |name: &str| -> PyResult<Bound<'_, PyAny>> {
                span.get_item(name)?.ok_or_else(||
                    pyo3::exceptions::PyValueError::new_err(format!("activation span missing {name}")))
            };
            let slots: Vec<u32> = required("slots")?.extract()?;
            let Some(slot) = slots.first().copied() else { continue };
            let pools: Vec<String> = match span.get_item("pools")? {
                Some(value) => value.extract()?,
                None => vec![default_pool.clone()],
            };
            let pool = pools.first().cloned().ok_or_else(||
                pyo3::exceptions::PyValueError::new_err("activation span has no pool"))?;
            inputs.push(FenceInput {
                lease: crate::compute_proofs::extract_lease(&required("lease")?)?,
                guard: required("guard")?.extract::<PyRef<'_, crate::forward_handoff::ProducerGuard>>()?.native_handle(),
                slot,
                pool,
            });
        }
        let preparation = py
            .without_gil(|| Preparation::new(inputs, serving_request, epoch))
            .map_err(crate::client::error)?;
        Ok(Self {
            pid: std::process::id(),
            finished: Arc::new(AtomicBool::new(false)),
            completion_gate: Arc::new(omni_native_runtime::io::StateMutex::new(())),
            inner: CompletionOwner::Prepared(Arc::new(preparation)),
            sessions: sessions.clone(),
            session,
            request,
            admission: admission.cloned(),
        })
    }
    fn prepare_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        if self.pid != std::process::id() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "activation inherited across fork",
            ));
        }
        if self.finished.load(Ordering::Acquire) {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "activation already completed",
            ));
        }
        let CompletionOwner::Prepared(owner) = &self.inner else {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "activation has existing producers",
            ));
        };
        let owner = owner.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move { owner.prepare().await },
            |values, py| Ok(values.into_pyobject(py)?.into_any().unbind()),
            errors_to_python,
            || Ok(()),
        )
    }
    #[getter]
    fn completed(&self) -> PyResult<bool> {
        if self.pid != std::process::id() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "activation completion inherited across fork",
            ));
        }
        Ok(self.finished.load(Ordering::Acquire))
    }
    fn finish_async(
        &self,
        py: Python<'_>,
        cancel: bool,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        if self.pid != std::process::id() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "activation completion inherited across fork",
            ));
        }
        let finished = self.finished.clone();
        let completion_gate = self.completion_gate.clone();
        let inner = self.inner.clone();
        let sessions = self.sessions.clone();
        let session = self.session.clone();
        let request = self.request.clone();
        let admission = self.admission.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move {
                let mut errors = Vec::new();
                {
                    // Serialize only signal admission and the final completion
                    // mark. Never hold this gate while joining physical IO:
                    // an in-flight cancel must still wake a normal drain.
                    let _gate = completion_gate.lock_async().await;
                    if finished.load(Ordering::Acquire) {return Ok(());}
                    if cancel {
                        if let Err(error) = sessions.signal(&session, &request).await {
                            errors.push(Arc::new(error));
                        }
                    }
                }
                // Signal failure cannot skip the independent physical fences.
                errors.extend(inner.finish(cancel).await);
                let result = if let Some(admission) = admission {
                    admission.finish_owned().await
                } else {
                    Ok(())
                };
                if let Err(error) = result {
                    errors.push(Arc::new(error));
                }
                if errors.is_empty() {
                    let _gate = completion_gate.lock_async().await;
                    finished.store(true, Ordering::Release);
                    Ok(())
                } else {
                    Err(errors)
                }
            },
            |(), py| Ok(py.None()),
            errors_to_python,
            || Ok(()),
        )
    }
}
