//! Incremental SDK forward sessions; routing, predecessor commits and terminal
//! lease decisions are owned by the native ForwardRunner.
use crate::{
    protocol::*,
    runtime::{forward::*, models::Fields},
};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyDict, PyList},
};
use serde::Deserialize;
use serde_json::json;
use std::{collections::HashMap, sync::Mutex};
#[derive(Deserialize)]
struct Options {
    request: RequestKey,
    activation_id: String,
    source_node: String,
    base_path: TokenPath,
    routes: Vec<ForwardRoute>,
    initial_predecessors: HashMap<String, String>,
    lease: Option<ForwardLeaseContext>,
}
struct State {
    runner: ForwardRunner,
    pending: Option<HashMap<String, String>>,
}
#[pyclass(
    name = "ForwardSession",
    module = "omni_flow.control_flow._native"
)]
struct PythonForwardSession {
    state: Mutex<State>,
}
fn events_to_python(py: Python<'_>, events: Vec<Event>) -> PyResult<Py<PyAny>> {
    let events = events
        .into_iter()
        .map(|event| crate::python_runtime_codec::event_carrier(py, event))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyList::new(py, events)?.into_any().unbind())
}
#[pymethods]
impl PythonForwardSession {
    #[new]
    fn new(
        py: Python<'_>,
        options: &Bound<'_, PyAny>,
        route_metadata: Vec<(Py<PyAny>, Py<PyAny>)>,
    ) -> PyResult<Self> {
        let mut o: Options = crate::python_protocol::from_python(options)?;
        if o.routes.len() != route_metadata.len() {
            return Err(PyValueError::new_err(
                "route metadata count does not match routes",
            ));
        }
        for (route, (user_meta, framework_meta)) in o.routes.iter_mut().zip(route_metadata) {
            route.user_meta = crate::python_payload::fields_from_python(user_meta.bind(py))?;
            route.framework_meta =
                crate::python_payload::fields_from_python(framework_meta.bind(py))?;
        }
        Ok(Self {
            state: Mutex::new(State {
                runner: ForwardRunner::new(
                    o.request,
                    o.activation_id,
                    o.source_node,
                    o.base_path,
                    o.routes,
                    o.initial_predecessors,
                    o.lease,
                ),
                pending: None,
            }),
        })
    }
    fn push(&self, py: Python<'_>, payload: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let payload: Fields = crate::python_payload::fields_from_python(payload)?;
        let mut state = self.state.lock().unwrap();
        if state.pending.is_some() {
            return Err(PyRuntimeError::new_err(
                "previous yield has unacknowledged deliveries",
            ));
        }
        let (events, next) = state
            .runner
            .prepare_yield(&payload)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        state.pending = Some(next);
        drop(state);
        events_to_python(py, events)
    }
    fn commit(&self) -> PyResult<()> {
        let mut state = self.state.lock().unwrap();
        let next = state
            .pending
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("no pending yield"))?;
        state.runner.commit_predecessors(next);
        Ok(())
    }
    #[pyo3(signature=(outcome,error=None))]
    fn finish(&self, py: Python<'_>, outcome: &str, error: Option<String>) -> PyResult<Py<PyAny>> {
        let outcome = serde_json::from_value(json!(outcome))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut state = self.state.lock().unwrap();
        state.pending = None;
        let mut events = vec![];
        let mut seals = vec![];
        let result = state
            .runner
            .finish(outcome, error, |event| {
                if matches!(event, Event::LeaseSeal(_)) {
                    seals.push(event);
                } else {
                    events.push(event);
                }
                Ok(())
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        drop(state);
        let value = PyDict::new(py);
        value.set_item("events", events_to_python(py, events)?)?;
        value.set_item("seals", events_to_python(py, seals)?)?;
        value.set_item("result", crate::python_protocol::to_python(py, &result)?)?;
        Ok(value.into_any().unbind())
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonForwardSession>()?;
    Ok(())
}
