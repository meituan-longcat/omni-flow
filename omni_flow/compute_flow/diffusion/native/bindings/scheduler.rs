//! Python DTO adaptation; all queue and permit transitions run in the native core.
use crate::{fairness, resource_admission as admission};
use omni_flow_diffusion_v2::scheduler as core;
use omni_native_runtime::bindings::python::PythonBoundary as _;
use parking_lot::Mutex;
use pyo3::class::gc::{PyTraverseError, PyVisit};
use pyo3::{
    exceptions::PyRuntimeError,
    prelude::*,
    types::{PyBool, PyDict, PyTuple},
};
use std::sync::Arc;
pyo3::create_exception!(
    omni_flow_data_flow_v2_native,
    NativeSchedulerError,
    PyRuntimeError
);
pyo3::create_exception!(
    omni_flow_data_flow_v2_native,
    NativeQueueFullError,
    NativeSchedulerError
);
pyo3::create_exception!(
    omni_flow_data_flow_v2_native,
    NativeDuplicateInvocationError,
    NativeSchedulerError
);
pyo3::create_exception!(
    omni_flow_data_flow_v2_native,
    NativeSessionOrderError,
    NativeSchedulerError
);
pyo3::create_exception!(
    omni_flow_data_flow_v2_native,
    NativeUnschedulableCandidateError,
    NativeSchedulerError
);
fn error(value: core::Error) -> PyErr {
    match value {
        core::Error::Full => NativeQueueFullError::new_err("scheduler waiting queue is full"),
        core::Error::Duplicate(id) => NativeDuplicateInvocationError::new_err(format!(
            "invocation is already queued or in flight: {id}"
        )),
        core::Error::Order => {
            NativeSessionOrderError::new_err("semantic chunk_index must increase within a session")
        }
        core::Error::Unschedulable(detail) => NativeUnschedulableCandidateError::new_err(format!(
            "candidate exceeds hard cap: {detail}"
        )),
        core::Error::Poison(detail) => admission::NativeAdmissionPoisonedError::new_err(detail),
        core::Error::Admission(detail) => admission::NativeAdmissionError::new_err(detail),
        core::Error::Invalid(detail) => NativeSchedulerError::new_err(detail),
    }
}
type Object = Arc<Py<PyAny>>;
fn demand(value: &Bound<'_, PyAny>) -> PyResult<omni_flow_diffusion_v2::admission::Demand> {
    let mut numbers = [0; 11];
    for (index, name) in omni_flow_diffusion_v2::admission::FIELDS.iter().enumerate() {
        numbers[index] = value.getattr(*name)?.extract()?;
    }
    let mut captured = omni_flow_diffusion_v2::admission::Demand::new(
        numbers,
        value.getattr("shared_page_ids")?.extract()?,
        value.getattr("estimator")?.extract()?,
    )
    .map_err(admission::NativeAdmissionError::new_err)?;
    let ty = value.get_type();
    captured.identity_type = format!(
        "{}.{}",
        ty.getattr("__module__")?.extract::<String>()?,
        ty.getattr("__qualname__")?.extract::<String>()?
    );
    Ok(captured)
}
fn candidate(value: &Bound<'_, PyAny>) -> PyResult<core::Candidate<Object>> {
    let compatibility = value.getattr("compatibility")?;
    let step = compatibility
        .getattr("fields")?
        .call_method1("get", ("step_index",))?;
    Ok(core::Candidate {
        payload: Arc::new(value.clone().unbind()),
        invocation: value.getattr("invocation_id")?.extract()?,
        request: value
            .getattr("request_generation")?
            .getattr("digest")?
            .extract()?,
        session: value.getattr("session_id")?.extract()?,
        compatibility: compatibility.getattr("digest")?.extract()?,
        collective: value.getattr("collective_signature")?.extract()?,
        chunk: value.getattr("chunk_index")?.extract()?,
        priority: value.getattr("priority")?.extract()?,
        deadline: value.getattr("deadline_ns")?.extract()?,
        enqueued: value.getattr("enqueued_ns")?.extract()?,
        ready: value.getattr("ready_after_ns")?.extract()?,
        backpressured: value.getattr("output_backpressured")?.extract()?,
        fusible: value.getattr("fusible")?.extract()?,
        initial: !step.is_instance_of::<PyBool>() && step.extract::<i64>().is_ok_and(|v| v == 0),
        rows: value.getattr("rows")?.len()? as u64,
        requests_limit: value.getattr("max_fused_requests")?.extract()?,
        rows_limit: value.getattr("max_fused_rows")?.extract()?,
        tokens_limit: value.getattr("max_fused_tokens")?.extract()?,
        demand: demand(&value.getattr("demand")?)?,
    })
}
#[pyclass(name = "NativeDiffusionScheduler", frozen)]
pub struct Scheduler {
    state: Mutex<core::Scheduler<Object, Object>>,
    admission: Arc<Mutex<omni_flow_diffusion_v2::admission::Admission>>,
    fairness: Arc<Mutex<omni_flow_diffusion_v2::fairness::Fairness>>,
    plan_type: Py<PyAny>,
    lease_adapter: Py<PyAny>,
    demand_adapter: Py<PyAny>,
}
impl Scheduler {
    fn project(&self, py: Python<'_>, plan: &core::Plan<Object, Object>) -> PyResult<Py<PyAny>> {
        let candidates = PyTuple::new(py, plan.candidates.iter().map(|c| c.payload.bind(py)))?;
        let mut rows = Vec::new();
        for c in &plan.candidates {
            for row in c.payload.bind(py).getattr("rows")?.try_iter()? {
                rows.push(row?.unbind());
            }
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("generation", plan.generation)?;
        kwargs.set_item(
            "compatibility",
            plan.candidates[0]
                .payload
                .bind(py)
                .getattr("compatibility")?,
        )?;
        kwargs.set_item("candidates", candidates)?;
        kwargs.set_item("rows", PyTuple::new(py, rows)?)?;
        kwargs.set_item(
            "demand",
            self.demand_adapter
                .bind(py)
                .call1((admission::write(plan.demand.clone()),))?,
        )?;
        kwargs.set_item(
            "collective_signature",
            PyTuple::new(py, &plan.candidates[0].collective)?,
        )?;
        kwargs.set_item(
            "admission_lease",
            self.lease_adapter
                .bind(py)
                .call1((admission::lease(plan.lease_id.clone(), plan.lease.clone()),))?,
        )?;
        self.plan_type
            .bind(py)
            .call((), Some(&kwargs))
            .map(Bound::unbind)
    }
}
#[pymethods]
impl Scheduler {
    fn __traverse__(&self, visit: PyVisit<'_>) -> std::result::Result<(), PyTraverseError> {
        visit.call(&self.plan_type)?;
        visit.call(&self.lease_adapter)?;
        visit.call(&self.demand_adapter)?;
        let state = self.state.lock();
        let mut seen = std::collections::BTreeSet::new();
        let mut payload = |object: &Object| {
            if seen.insert(Arc::as_ptr(object) as usize) {
                visit.call(object.as_ref())?;
            }
            Ok::<_, PyTraverseError>(())
        };
        for object in state.waiting() {
            payload(&object)?;
        }
        for plan in state.inflight.values() {
            for candidate in &plan.candidates {
                payload(&candidate.payload)?;
            }
            if let Some((_, object)) = &plan.projection {
                payload(object)?;
            }
        }
        Ok(())
    }
    #[new]
    fn new(
        admission: &admission::Admission,
        fairness: &fairness::FairQueue,
        config: (usize, usize, u64, u64),
        plan_type: Py<PyAny>,
        lease_adapter: Py<PyAny>,
        demand_adapter: Py<PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            state: Mutex::new(
                core::Scheduler::new(core::Config {
                    capacity: config.0,
                    scan: config.1,
                    wait: config.2,
                    initial_wait: config.3,
                })
                .map_err(error)?,
            ),
            admission: admission.inner.clone(),
            fairness: fairness.inner.clone(),
            plan_type,
            lease_adapter,
            demand_adapter,
        })
    }
    #[getter]
    fn waiting(&self, py: Python<'_>) -> Vec<Py<PyAny>> {
        self.state
            .lock()
            .waiting()
            .iter()
            .map(|o| o.clone_ref(py))
            .collect()
    }
    #[getter]
    fn metrics(&self) -> (usize, usize, u64, u64, u64, u64) {
        self.state.lock().metrics()
    }
    pub(crate) fn submit(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let value = candidate(value)?;
        py.without_gil(|| self.state.lock().submit(value, &self.admission.lock()))
            .map_err(error)
    }
    pub(crate) fn abort_queued(&self, py: Python<'_>, request: &str) -> Vec<Py<PyAny>> {
        self.state
            .lock()
            .abort_queued(request)
            .iter()
            .map(|o| o.clone_ref(py))
            .collect()
    }
    fn schedule(
        &self,
        py: Python<'_>,
        now_ns: u64,
    ) -> PyResult<(Option<Py<PyAny>>, Vec<Py<PyAny>>, usize)> {
        let (tick, plan) = py
            .without_gil(|| {
                let mut state = self.state.lock();
                let tick = state.schedule(
                    now_ns,
                    &mut self.admission.lock(),
                    &mut self.fairness.lock(),
                )?;
                let plan = tick.generation.map(|id| state.inflight[&id].clone());
                Ok::<_, core::Error>((tick, plan))
            })
            .map_err(error)?;
        let projected = if let Some(plan) = plan {
            let result = self.project(py, &plan).and_then(|value| {
                Ok((
                    value.bind(py).getattr("digest")?.extract::<String>()?,
                    value,
                ))
            });
            match result {
                Ok((digest, value)) => {
                    self.state
                        .lock()
                        .inflight
                        .get_mut(&plan.generation)
                        .unwrap()
                        .projection = Some((digest, Arc::new(value.clone_ref(py))));
                    Some(value)
                }
                Err(original) => {
                    let removed = { self.state.lock().inflight.remove(&plan.generation) };
                    drop(removed);
                    self.admission
                        .lock()
                        .release(&plan.lease_id)
                        .map_err(admission::NativeAdmissionError::new_err)?;
                    return Err(original);
                }
            }
        } else {
            None
        };
        Ok((
            projected,
            tick.expired.iter().map(|o| o.clone_ref(py)).collect(),
            tick.skips,
        ))
    }
    #[pyo3(signature=(digest,actual=None))]
    pub(crate) fn complete(
        &self,
        py: Python<'_>,
        digest: &str,
        actual: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let actual = actual.map(demand).transpose()?;
        let plan = py
            .without_gil(|| {
                let plan = self.state.lock().remove(digest)?;
                let mut admission = self.admission.lock();
                let result = admission
                    .report_actual(&plan.lease_id, actual.as_ref().unwrap_or(&plan.demand));
                let release = admission.release(&plan.lease_id);
                result?;
                release?;
                Ok::<_, core::Error>(plan)
            })
            .map_err(error)?;
        Ok(plan.projection.unwrap().1.clone_ref(py))
    }
}
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Scheduler>()?;
    module.add(
        "NativeSchedulerError",
        module.py().get_type::<NativeSchedulerError>(),
    )?;
    module.add(
        "NativeQueueFullError",
        module.py().get_type::<NativeQueueFullError>(),
    )?;
    module.add(
        "NativeDuplicateInvocationError",
        module.py().get_type::<NativeDuplicateInvocationError>(),
    )?;
    module.add(
        "NativeSessionOrderError",
        module.py().get_type::<NativeSessionOrderError>(),
    )?;
    module.add(
        "NativeUnschedulableCandidateError",
        module.py().get_type::<NativeUnschedulableCandidateError>(),
    )
}
