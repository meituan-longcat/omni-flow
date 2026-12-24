//! DTO conversion only; admission state and budget decisions live in Rust.
use omni_flow_diffusion_v2::admission as core;
use parking_lot::Mutex;
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use std::sync::Arc;
pyo3::create_exception!(
    omni_flow_data_flow_v2_native,
    NativeAdmissionError,
    PyRuntimeError
);
pyo3::create_exception!(
    omni_flow_data_flow_v2_native,
    NativeAdmissionPoisonedError,
    NativeAdmissionError
);
pub(crate) type DemandWire = ([u64; 11], Vec<String>, String, String);
pub(crate) type LeaseWire = (String, u64, u64, DemandWire, Vec<DemandWire>, bool);
type Violations = Vec<(String, u64, u64)>;
fn err(message: String) -> PyErr {
    NativeAdmissionError::new_err(message)
}
fn read(wire: DemandWire) -> PyResult<core::Demand> {
    let mut demand = core::Demand::new(wire.0, wire.1, wire.2).map_err(err)?;
    if wire.3.is_empty() {
        return Err(err("resource demand type identity must be non-empty".into()));
    }
    demand.identity_type = wire.3;
    Ok(demand)
}
pub(crate) fn write(demand: core::Demand) -> DemandWire {
    (
        demand.values,
        demand.shared.into_iter().collect(),
        demand.estimator,
        demand.identity_type,
    )
}
fn read_many(values: Vec<DemandWire>) -> PyResult<Vec<core::Demand>> {
    values.into_iter().map(read).collect()
}
pub(crate) fn lease(id: String, lease: core::Lease) -> LeaseWire {
    (
        id,
        lease.generation,
        lease.count,
        write(lease.demand),
        lease.individual.into_iter().map(write).collect(),
        lease.released,
    )
}
fn violations(values: Vec<core::Violation>) -> Violations {
    values
        .into_iter()
        .map(|v| (v.resource, v.requested, v.limit))
        .collect()
}
#[pyfunction]
fn normalize_resource_demand(demand: DemandWire) -> PyResult<DemandWire> {
    read(demand).map(write)
}
#[pyfunction]
fn combine_resource_demands(demands: Vec<DemandWire>, maximum: bool) -> PyResult<DemandWire> {
    core::Demand::combine(&read_many(demands)?, maximum)
        .map(write)
        .map_err(err)
}
#[pyfunction]
fn resource_demand_totals(demand: DemandWire) -> PyResult<(u64, u64)> {
    let demand = read(demand)?;
    Ok((
        demand.total_pages().map_err(err)?,
        demand.protected_bytes().map_err(err)?,
    ))
}
#[pyfunction]
fn validate_admission_budget(budget: [u64; 12]) -> PyResult<()> {
    core::Budget::new(budget).map(|_| ()).map_err(err)
}
#[pyfunction]
fn check_admission_budget(
    budget: [u64; 12],
    demand: DemandWire,
    request_count: u64,
    running_request_count: u64,
    individual: Vec<DemandWire>,
    require_private: bool,
) -> PyResult<Violations> {
    core::Budget::new(budget)
        .map_err(err)?
        .check(
            &read(demand)?,
            request_count,
            running_request_count,
            &read_many(individual)?,
            require_private,
        )
        .map(violations)
        .map_err(err)
}
#[pyclass(name = "NativeAdmissionController", frozen)]
pub struct Admission {
    pub inner: Arc<Mutex<core::Admission>>,
}
#[pymethods]
impl Admission {
    #[new]
    fn new(budget: [u64; 12]) -> PyResult<Self> {
        Ok(Self {
            inner: Arc::new(Mutex::new(core::Admission::new(
                core::Budget::new(budget).map_err(err)?,
            ))),
        })
    }
    #[getter]
    fn budget(&self) -> [u64; 12] {
        self.inner.lock().budget.0
    }
    #[getter]
    fn poison_reason(&self) -> Option<String> {
        self.inner.lock().poison.clone()
    }
    #[getter]
    fn active_leases(&self) -> Vec<LeaseWire> {
        self.inner
            .lock()
            .active()
            .into_iter()
            .map(|(id, value)| lease(id, value))
            .collect()
    }
    #[getter]
    fn active_demand(&self) -> PyResult<DemandWire> {
        self.inner.lock().active_demand().map(write).map_err(err)
    }
    fn check(
        &self,
        demand: DemandWire,
        request_count: u64,
        individual: Vec<DemandWire>,
    ) -> PyResult<Violations> {
        let demand = read(demand)?;
        let individual = read_many(individual)?;
        let state = self.inner.lock();
        if let Some(reason) = &state.poison {
            return Err(NativeAdmissionPoisonedError::new_err(reason.clone()));
        }
        state
            .check(&demand, request_count, &individual)
            .map(violations)
            .map_err(err)
    }
    fn acquire(
        &self,
        demand: DemandWire,
        request_count: u64,
        individual: Vec<DemandWire>,
    ) -> PyResult<LeaseWire> {
        let demand = read(demand)?;
        let individual = read_many(individual)?;
        let mut state = self.inner.lock();
        if let Some(reason) = &state.poison {
            return Err(NativeAdmissionPoisonedError::new_err(reason.clone()));
        }
        state
            .acquire(demand, request_count, individual, core::lease_identity)
            .map(|(id, value)| lease(id, value))
            .map_err(err)
    }
    fn release(&self, id: String) -> PyResult<LeaseWire> {
        self.inner
            .lock()
            .release(&id)
            .map(|value| lease(id, value))
            .map_err(err)
    }
    fn report_actual(&self, id: String, actual: DemandWire) -> PyResult<Violations> {
        self.inner
            .lock()
            .report_actual(&id, &read(actual)?)
            .map(violations)
            .map_err(err)
    }
}
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<RequestAdmission>()?;
    module.add_function(wrap_pyfunction!(plan_request_admission,module)?)?;
    module.add(
        "NativeAdmissionError",
        module.py().get_type::<NativeAdmissionError>(),
    )?;
    module.add(
        "NativeAdmissionPoisonedError",
        module.py().get_type::<NativeAdmissionPoisonedError>(),
    )?;
    module.add_class::<Admission>()?;
    module.add_function(wrap_pyfunction!(normalize_resource_demand, module)?)?;
    module.add_function(wrap_pyfunction!(combine_resource_demands, module)?)?;
    module.add_function(wrap_pyfunction!(resource_demand_totals, module)?)?;
    module.add_function(wrap_pyfunction!(validate_admission_budget, module)?)?;
    module.add_function(wrap_pyfunction!(check_admission_budget, module)?)
}

#[pyclass(name="NativeRequestAdmission",frozen)]
pub struct RequestAdmission {admitted:std::sync::atomic::AtomicBool}
#[pymethods]
impl RequestAdmission {
    #[new] pub(crate) fn new()->Self {Self {admitted:std::sync::atomic::AtomicBool::new(false)}}
    #[getter] pub(crate) fn admitted(&self)->bool {self.admitted.load(std::sync::atomic::Ordering::Acquire)}
}
#[pyfunction]
#[pyo3(signature=(rows,capacity,now))]
pub(crate) fn plan_request_admission(py:Python<'_>,rows:Vec<(Py<RequestAdmission>,bool,bool,bool,Option<u64>)>,
    capacity:Option<usize>,now:u64)->PyResult<Vec<(usize,&'static str)>> {
    let mut identities=std::collections::HashSet::new();
    for (owner,..) in &rows {
        if !identities.insert(owner.as_ptr() as usize) {return Err(err("duplicate request admission owner".into()));}
    }
    let snapshots=rows.iter().map(|(owner,stopped,queued,draining,deadline)|core::RequestSnapshot {
        admitted:owner.borrow(py).admitted(),stopped:*stopped,queued:*queued,draining:*draining,deadline:*deadline,
    }).collect::<Vec<_>>();
    let (admitted,actions)=core::plan_requests(&snapshots,capacity,now).map_err(err)?;
    for index in admitted {rows[index].0.borrow(py).admitted.store(true,std::sync::atomic::Ordering::Release);}
    Ok(actions.into_iter().map(|action|match action {
        core::RequestAction::Expire(index)=>(index,"expire"),
        core::RequestAction::Drain(index)=>(index,"drain"),
        core::RequestAction::Prepare(index)=>(index,"prepare"),
    }).collect())
}
