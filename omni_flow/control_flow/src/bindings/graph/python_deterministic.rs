//! Native queues for the manually driven semantic executor. Python invokes only
//! application handlers and awaits SDK callbacks; all reducer decisions stay native.
use crate::{
    protocol::ActivationOutcome,
    python::{PythonCompiledGraph, PythonNodeRuntime},
    runtime::{
        deterministic::DeterministicEngine,
        models::{ActivationRequest, RuntimeAction},
    },
};
use pyo3::{
    exceptions::{PyIndexError, PyValueError},
    prelude::*,
    types::PyDict,
};
use std::{collections::VecDeque, sync::Mutex};
fn error(e: impl ToString) -> PyErr {
    PyValueError::new_err(e.to_string())
}
#[pyclass(
    name = "DeterministicTransport",
    module = "omni_flow.control_flow._native"
)]
struct Transport {
    pending: Mutex<Vec<Py<PyAny>>>,
    delivered: Mutex<Vec<Py<PyAny>>>,
}
fn index(i: isize, n: usize) -> PyResult<usize> {
    let i = if i < 0 { n as isize + i } else { i };
    if i < 0 || i as usize >= n {
        Err(PyIndexError::new_err(
            "transport pending index out of range",
        ))
    } else {
        Ok(i as usize)
    }
}
#[pymethods]
impl Transport {
    #[new]
    fn new() -> Self {
        Self {
            pending: Mutex::new(vec![]),
            delivered: Mutex::new(vec![]),
        }
    }
    fn send(&self, message: Py<PyAny>) {
        self.pending.lock().unwrap().push(message);
    }
    fn pop(&self, i: isize) -> PyResult<Py<PyAny>> {
        let mut p = self.pending.lock().unwrap();
        let i = index(i, p.len())?;
        Ok(p.remove(i))
    }
    fn acknowledge(&self, message: Py<PyAny>) {
        self.delivered.lock().unwrap().push(message);
    }
    fn duplicate(&self, py: Python<'_>, i: isize) -> PyResult<()> {
        let mut p = self.pending.lock().unwrap();
        let value = p[index(i, p.len())?].clone_ref(py);
        let insert = i + 1;
        let insert = if insert < 0 {
            (p.len() as isize + insert).max(0) as usize
        } else {
            (insert as usize).min(p.len())
        };
        p.insert(insert, value);
        Ok(())
    }
    #[getter]
    fn pending(&self, py: Python<'_>) -> Vec<Py<PyAny>> {
        self.pending
            .lock()
            .unwrap()
            .iter()
            .map(|v| v.clone_ref(py))
            .collect()
    }
    #[getter]
    fn delivered(&self, py: Python<'_>) -> Vec<Py<PyAny>> {
        self.delivered
            .lock()
            .unwrap()
            .iter()
            .map(|v| v.clone_ref(py))
            .collect()
    }
}
#[derive(Default)]
struct Queues {
    actions: VecDeque<ActivationRequest>,
    completed: Vec<ActivationRequest>,
}
#[pyclass(
    name = "DeterministicExecutor",
    module = "omni_flow.control_flow._native"
)]
struct Executor {
    routes: DeterministicEngine,
    queues: Mutex<Queues>,
}
fn collect(q: &mut Queues, actions: Vec<RuntimeAction>) {
    q.actions
        .extend(actions.into_iter().filter_map(|a| match a {
            RuntimeAction::Activation(v) => Some(v),
            _ => None,
        }));
}
#[pymethods]
impl Executor {
    #[new]
    fn new(plan: &PythonCompiledGraph) -> Self {
        Self {
            routes: DeterministicEngine::new(plan.plan.clone(), Default::default()),
            queues: Mutex::new(Queues::default()),
        }
    }
    fn routes(&self, py: Python<'_>, source: &str) -> PyResult<Py<PyAny>> {
        crate::python_protocol::to_python(py, &self.routes.routes_from(source).map_err(error)?)
    }
    fn receive(
        &self,
        py: Python<'_>,
        node: &PythonNodeRuntime,
        event: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let event = crate::python_runtime_codec::event_from_python(event)?;
        let actions = node.state()?.handle(event).map_err(error)?;
        {
            let mut queue = self.queues.lock().unwrap();
            queue
                .actions
                .extend(actions.iter().filter_map(|action| match action {
                    RuntimeAction::Activation(action) => Some(action.clone()),
                    _ => None,
                }));
        }
        crate::python_runtime_codec::actions_to_python(py, actions)
    }
    fn next(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let action = self.queues.lock().unwrap().actions.pop_front();
        action
            .map(|action| {
                crate::python_runtime_codec::action_carrier(py, RuntimeAction::Activation(action))
            })
            .transpose()
    }
    fn finish(
        &self,
        node: &PythonNodeRuntime,
        action: &Bound<'_, PyAny>,
        failed: bool,
    ) -> PyResult<()> {
        let action = crate::python_runtime_codec::action_from_python(action)?;
        let mut node = node.state()?;
        let running = node
            .running_activations()
            .any(|v| v.activation_id == action.activation_id);
        let released = if running {
            node.complete_activation(
                &action.activation_id,
                if failed {
                    ActivationOutcome::Failed
                } else {
                    ActivationOutcome::Done
                },
                None,
                None,
            )
            .map_err(error)?
        } else {
            vec![]
        };
        let mut q = self.queues.lock().unwrap();
        collect(&mut q, released);
        q.completed.push(action);
        Ok(())
    }
    fn snapshot(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (actions, completed) = {
            let queue = self.queues.lock().unwrap();
            (
                queue
                    .actions
                    .iter()
                    .cloned()
                    .map(RuntimeAction::Activation)
                    .collect(),
                queue
                    .completed
                    .iter()
                    .cloned()
                    .map(RuntimeAction::Activation)
                    .collect(),
            )
        };
        let value = PyDict::new(py);
        value.set_item(
            "actions",
            crate::python_runtime_codec::actions_to_python(py, actions)?,
        )?;
        value.set_item(
            "completed",
            crate::python_runtime_codec::actions_to_python(py, completed)?,
        )?;
        Ok(value.into_any().unbind())
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Transport>()?;
    module.add_class::<Executor>()?;
    Ok(())
}
