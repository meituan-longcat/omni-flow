//! Public predecessor, lease and order views use the execution core's reducers.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::python_roles::PythonRequestKey;
use crate::{
    protocol::Event,
    runtime::{
        leases::LeaseRegistry,
        order::OrderBarrier,
        predecessor::{Milestone, PredecessorLedger},
    },
    Error,
};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::sync::Mutex;
fn error(_py: Python<'_>, error: Error) -> PyErr {
    if matches!(error, Error::Protocol(_)) {
        crate::python::ProtocolInvariantError::new_err(error.to_string())
    } else {
        crate::python::RuntimeInvariantError::new_err(error.to_string())
    }
}
fn milestone(value: u8) -> PyResult<Milestone> {
    match value {
        0 => Ok(Milestone::Observed),
        1 => Ok(Milestone::ContributionCommitted),
        2 => Ok(Milestone::ActivationSettled),
        _ => Err(PyValueError::new_err("invalid milestone")),
    }
}
fn milestone_number(value: Milestone) -> u8 {
    match value {
        Milestone::Observed => 0,
        Milestone::ContributionCommitted => 1,
        Milestone::ActivationSettled => 2,
    }
}
#[pyclass(
    name = "PredecessorLedger",
    module = "omni_flow.control_flow._native"
)]
struct PythonPredecessorLedger {
    ledger: Mutex<PredecessorLedger<Py<PyAny>>>,
}
#[pymethods]
impl PythonPredecessorLedger {
    #[new]
    fn new() -> Self {
        Self {
            ledger: Mutex::new(PredecessorLedger::new()),
        }
    }
    #[pyo3(signature=(delivery_id,predecessor_delivery_id,required,value))]
    fn admit(
        &self,
        py: Python<'_>,
        delivery_id: String,
        predecessor_delivery_id: Option<String>,
        required: u8,
        value: Py<PyAny>,
    ) -> PyResult<bool> {
        let required = milestone(required)?;
        py.without_gil(|| {
            self.ledger.lock().unwrap().admit(
                &delivery_id,
                predecessor_delivery_id.as_deref(),
                required,
                value,
            )
        })
        .map(|value| value.is_some())
        .map_err(|err| error(py, err))
    }
    fn milestone(&self, id: &str) -> Option<u8> {
        self.ledger
            .lock()
            .unwrap()
            .milestone(id)
            .map(milestone_number)
    }
    fn mark(&self, py: Python<'_>, id: &str, value: u8) -> PyResult<Vec<Py<PyAny>>> {
        let value = milestone(value)?;
        Ok(py.without_gil(|| self.ledger.lock().unwrap().mark(id, value)))
    }
    #[pyo3(signature=(value=2))]
    fn settle_all(&self, py: Python<'_>, value: u8) -> PyResult<Vec<Py<PyAny>>> {
        let value = milestone(value)?;
        Ok(py.without_gil(|| self.ledger.lock().unwrap().settle_all(value)))
    }
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.ledger
            .lock()
            .unwrap()
            .close()
            .map_err(|err| error(py, err))
    }
    fn discard(&self, py: Python<'_>, id: &str) {
        py.without_gil(|| self.ledger.lock().unwrap().discard(id));
    }
    fn forget(&self, py: Python<'_>, ids: Vec<String>) {
        py.without_gil(|| {
            self.ledger
                .lock()
                .unwrap()
                .forget(ids.iter().map(String::as_str))
        });
    }
    fn unresolved_predecessors(&self) -> Vec<String> {
        self.ledger
            .lock()
            .unwrap()
            .unresolved_predecessors()
            .into_iter()
            .map(str::to_owned)
            .collect()
    }
    #[pyo3(signature=(ids=None))]
    fn pending_values(&self, py: Python<'_>, ids: Option<Vec<String>>) -> Vec<Py<PyAny>> {
        let ledger = self.ledger.lock().unwrap();
        match ids {
            None => ledger
                .pending_values()
                .map(|value| value.clone_ref(py))
                .collect(),
            Some(ids) => ids
                .iter()
                .filter_map(|id| ledger.pending_value(id))
                .map(|value| value.clone_ref(py))
                .collect(),
        }
    }
    fn has_pending(&self, ids: Vec<String>) -> bool {
        self.ledger
            .lock()
            .unwrap()
            .has_pending(ids.iter().map(String::as_str))
    }
    fn __len__(&self) -> usize {
        self.ledger.lock().unwrap().len()
    }
}
#[pyclass(name = "LeaseRegistry", module = "omni_flow.control_flow._native")]
pub(crate) struct PythonLeaseRegistry {
    pub(crate) ledger: Mutex<LeaseRegistry>,
}
#[pymethods]
impl PythonLeaseRegistry {
    #[new]
    fn new() -> Self {
        Self {
            ledger: Mutex::new(LeaseRegistry::new()),
        }
    }
    fn seal(&self, py: Python<'_>, event: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
        let event = crate::python_runtime_codec::event_from_python(event)?;
        let Event::LeaseSeal(event) = event else {
            return Err(PyValueError::new_err("expected LeaseSeal"));
        };
        self.ledger
            .lock()
            .unwrap()
            .seal(event)
            .map_err(|err| error(py, err))
    }
    fn state(&self, id: &str) -> String {
        serde_json::to_value(self.ledger.lock().unwrap().state(id))
            .unwrap()
            .as_str()
            .unwrap()
            .into()
    }
    fn record(&self, py: Python<'_>, id: &str) -> PyResult<Py<PyAny>> {
        let mut record = py.without_gil(|| self.ledger.lock().unwrap().record(id).clone());
        let seal = record.seal.take();
        let value = crate::python_protocol::to_python(py, &record)?;
        value.bind(py).set_item(
            "seal",
            seal.map(|seal| crate::python_runtime_codec::event_carrier(py, Event::LeaseSeal(seal)))
                .transpose()?
                .unwrap_or_else(|| py.None()),
        )?;
        Ok(value)
    }
    fn is_resolved(&self, id: &str) -> bool {
        self.ledger.lock().unwrap().is_resolved(id)
    }
    #[pyo3(signature=(scope,occurrence,slot,request=None))]
    fn scope_slot_resolved(
        &self,
        scope: &str,
        occurrence: &str,
        slot: &str,
        request: Option<&PythonRequestKey>,
    ) -> PyResult<bool> {
        let request = request.map(|request| request.request.clone());
        Ok(self.ledger.lock().unwrap().scope_slot_resolved(
            scope,
            occurrence,
            slot,
            request.as_ref(),
        ))
    }
    fn unresolved(&self) -> Vec<String> {
        let ledger = self.ledger.lock().unwrap();
        let mut ids = ledger
            .unresolved()
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        ids.sort();
        ids
    }
    fn discard_request(&self, request: &PythonRequestKey) -> PyResult<usize> {
        Ok(self
            .ledger
            .lock()
            .unwrap()
            .discard_request(&request.request))
    }
    fn __len__(&self) -> usize {
        self.ledger.lock().unwrap().len()
    }
}
#[pyclass(name = "OrderBarrier", module = "omni_flow.control_flow._native")]
struct PythonOrderBarrier {
    ledger: Mutex<OrderBarrier>,
}
#[pymethods]
impl PythonOrderBarrier {
    #[new]
    fn new() -> Self {
        Self {
            ledger: Mutex::new(OrderBarrier::new()),
        }
    }
    #[pyo3(signature=(request,node_key,lane_id,order_event_id,group_id,delivery_id,expected_groups))]
    #[allow(clippy::too_many_arguments)]
    fn register(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        node_key: &str,
        lane_id: &str,
        order_event_id: &str,
        group_id: &str,
        delivery_id: &str,
        expected_groups: Vec<String>,
    ) -> PyResult<()> {
        let request = request.request.clone();
        py.without_gil(|| {
            self.ledger.lock().unwrap().register(
                &request,
                node_key,
                lane_id,
                order_event_id,
                group_id,
                delivery_id,
                &expected_groups,
            )
        })
        .map_err(|err| error(py, err))
    }
    #[pyo3(signature=(request,node_key,lane_id,order_event_id,group_id,outcome,activation_id=None,reason=None))]
    #[allow(clippy::too_many_arguments)]
    fn settle_group(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        node_key: &str,
        lane_id: &str,
        order_event_id: &str,
        group_id: &str,
        outcome: &str,
        activation_id: Option<&str>,
        reason: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let request = request.request.clone();
        let outcome = crate::python::outcome(outcome)?;
        let (event, deliveries) = py
            .without_gil(|| {
                self.ledger.lock().unwrap().settle_group(
                    &request,
                    node_key,
                    lane_id,
                    order_event_id,
                    group_id,
                    outcome,
                    activation_id,
                    reason,
                )
            })
            .map_err(|err| error(py, err))?;
        let value = pyo3::types::PyDict::new(py);
        value.set_item(
            "event",
            event
                .map(|event| {
                    crate::python_runtime_codec::event_carrier(
                        py,
                        Event::ActivationSettlement(event),
                    )
                })
                .transpose()?
                .unwrap_or_else(|| py.None()),
        )?;
        value.set_item("deliveries", deliveries)?;
        Ok(value.into_any().unbind())
    }
    fn discard_request(&self, request: &PythonRequestKey) -> PyResult<usize> {
        Ok(self
            .ledger
            .lock()
            .unwrap()
            .discard_request(&request.request))
    }
    fn snapshot(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value = py.without_gil(|| self.ledger.lock().unwrap().snapshot());
        crate::python_payload::to_py(py, &value)
    }
    fn __len__(&self) -> usize {
        self.ledger.lock().unwrap().len()
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonPredecessorLedger>()?;
    module.add_class::<PythonLeaseRegistry>()?;
    module.add_class::<PythonOrderBarrier>()?;
    Ok(())
}
