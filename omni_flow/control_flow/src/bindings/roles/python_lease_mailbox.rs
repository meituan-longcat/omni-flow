//! Native command ownership for opaque async context managers executed on the
//! original Python caller task. Rust retains scopes, order and completion;
//! Python only drives the SDK awaitable on its required task/context.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::python_execution::future_to_python;
use crate::roles::lease::Flight;
use crate::Error;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};

struct Scope {
    factory: Py<PyAny>,
    kwargs: Py<PyDict>,
    entered: Mutex<Option<Py<PyAny>>>,
}
struct Completion {
    result: Option<PyResult<Py<PyAny>>>,
    cancelled: bool,
    cancel_requested: bool,
}
struct Command {
    scope: Arc<Scope>,
    exit_args: Option<Py<PyTuple>>,
    completion: Mutex<Completion>,
    wake: Condvar,
    finished: Arc<Flight>,
}
#[derive(Default)]
struct State {
    commands: VecDeque<Arc<Command>>,
    ready: Vec<Arc<Flight>>,
    active: Option<Arc<Command>>,
    task: Option<(Py<PyAny>, Py<PyAny>)>,
}
#[pyclass(
    name = "LeaseSdkMailbox",
    module = "omni_flow.control_flow._native"
)]
pub struct Mailbox {
    state: Arc<Mutex<State>>,
}
#[pyclass(name = "LeaseSdkScope", module = "omni_flow.control_flow._native")]
struct ScopeHandle {
    scope: Arc<Scope>,
    state: Arc<Mutex<State>>,
}
#[pyclass(
    name = "LeaseSdkCommand",
    module = "omni_flow.control_flow._native"
)]
struct CommandHandle {
    command: Arc<Command>,
    state: Arc<Mutex<State>>,
}

impl ScopeHandle {
    fn enqueue(&self, exit_args: Option<Py<PyTuple>>) -> Arc<Command> {
        let command = Arc::new(Command {
            scope: self.scope.clone(),
            exit_args,
            completion: Mutex::new(Completion {
                result: None,
                cancelled: false,
                cancel_requested: false,
            }),
            wake: Condvar::new(),
            finished: Flight::new(),
        });
        let ready = {
            let mut state = self.state.lock().unwrap();
            state.commands.push_back(command.clone());
            std::mem::take(&mut state.ready)
        };
        for waiter in ready {
            waiter.complete(Ok(()));
        }
        command
    }
    fn invoke_async(&self, py: Python<'_>, exit_args: Option<Py<PyTuple>>) -> PyResult<Py<PyAny>> {
        let command = self.enqueue(exit_args);
        let ready = command.finished.wait();
        omni_native_runtime::bindings::future::owned_future_to_python(py, async move {
            ready.await.ok_or_else(|| PyRuntimeError::new_err("SDK command mailbox closed"))?
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
            let result = command.completion.lock().unwrap().result.take().unwrap();
            result
        }, |value, _py| Ok(value), |error| error)
    }
    fn invoke(&self, py: Python<'_>, exit_args: Option<Py<PyTuple>>) -> PyResult<Py<PyAny>> {
        let command = self.enqueue(exit_args);
        py.without_gil(|| {
            let mut completion = command.completion.lock().unwrap();
            while completion.result.is_none() {
                completion = command.wake.wait(completion).unwrap();
            }
            completion.result.take().unwrap()
        })
    }
}
#[pymethods]
impl Mailbox {
    #[new]
    fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(State::default())),
        }
    }
    fn bind(&self, task: Py<PyAny>, event_loop: Py<PyAny>) {
        let previous = self.state.lock().unwrap().task.replace((task, event_loop));
        drop(previous);
    }
    fn scope(&self, factory: Py<PyAny>, kwargs: Py<PyDict>) -> ScopeHandle {
        ScopeHandle {
            scope: Arc::new(Scope {
                factory,
                kwargs,
                entered: Mutex::new(None),
            }),
            state: self.state.clone(),
        }
    }
    fn ready(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let ready = Flight::new();
        let signal = {
            let mut state = self.state.lock().unwrap();
            if state.commands.is_empty() {
                state.ready.push(ready.clone());
                false
            } else {
                true
            }
        };
        if signal {
            ready.complete(Ok(()));
        }
        let future = ready.wait();
        future_to_python(py, async move {
            future
                .await
                .ok_or_else(|| Error::Runtime("SDK command mailbox closed".into()))??;
            Ok(serde_json::Value::Bool(true))
        })
    }
    fn pop(&self) -> Option<CommandHandle> {
        let mut state = self.state.lock().unwrap();
        let command = state.commands.pop_front()?;
        state.active = Some(command.clone());
        Some(CommandHandle {
            command,
            state: self.state.clone(),
        })
    }
    fn clear(&self) {
        let retired = {
            let mut state = self.state.lock().unwrap();
            (state.task.take(), std::mem::take(&mut state.ready))
        };
        drop(retired);
    }
    fn cancel_active(&self, py: Python<'_>) -> PyResult<()> {
        let task = {
            let state = self.state.lock().unwrap();
            for command in &state.commands {
                if command.exit_args.is_none() {
                    command.completion.lock().unwrap().cancel_requested = true;
                }
            }
            if let Some(command) = &state.active {
                if command.exit_args.is_none() {
                    command.completion.lock().unwrap().cancel_requested = true;
                    state
                        .task
                        .as_ref()
                        .map(|(task, event_loop)| (task.clone_ref(py), event_loop.clone_ref(py)))
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some((task, event_loop)) = task {
            event_loop.call_method1(
                py,
                "call_soon_threadsafe",
                (task.bind(py).getattr("cancel")?,),
            )?;
        }
        Ok(())
    }
}
#[pymethods]
impl ScopeHandle {
    fn enter_async(&self, py: Python<'_>) -> PyResult<Py<PyAny>> { self.invoke_async(py, None) }
    fn exit_async(&self, py: Python<'_>, kind: Py<PyAny>, error: Py<PyAny>, traceback: Py<PyAny>) -> PyResult<Py<PyAny>> {
        self.invoke_async(py, Some(PyTuple::new(py, [kind, error, traceback])?.unbind()))
    }
    fn enter(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.invoke(py, None)
    }
    fn exit(
        &self,
        py: Python<'_>,
        kind: Py<PyAny>,
        error: Py<PyAny>,
        traceback: Py<PyAny>,
    ) -> PyResult<Py<PyAny>> {
        self.invoke(
            py,
            Some(PyTuple::new(py, [kind, error, traceback])?.unbind()),
        )
    }
}
#[pymethods]
impl CommandHandle {
    #[getter]
    fn is_exit(&self) -> bool {
        self.command.exit_args.is_some()
    }
    #[getter]
    fn cancel_requested(&self) -> bool {
        self.command.completion.lock().unwrap().cancel_requested
    }
    #[getter]
    fn factory(&self, py: Python<'_>) -> Py<PyAny> {
        self.command.scope.factory.clone_ref(py)
    }
    #[getter]
    fn kwargs(&self, py: Python<'_>) -> Py<PyDict> {
        self.command.scope.kwargs.clone_ref(py)
    }
    #[getter]
    fn scope(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.command
            .scope
            .entered
            .lock()
            .unwrap()
            .as_ref()
            .map(|scope| scope.clone_ref(py))
            .ok_or_else(|| PyRuntimeError::new_err("SDK scope has not entered"))
    }
    #[getter]
    fn arguments(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        self.command
            .exit_args
            .as_ref()
            .map(|args| args.clone_ref(py))
            .ok_or_else(|| PyRuntimeError::new_err("SDK command is not an exit"))
    }
    fn cancellation(&self) -> bool {
        let mut state = self.command.completion.lock().unwrap();
        let first = !state.cancelled;
        state.cancelled = true;
        first
    }
    #[pyo3(signature=(value=None,error=None,scope=None))]
    fn complete(
        &self,
        py: Python<'_>,
        value: Option<Py<PyAny>>,
        error: Option<Bound<'_, PyAny>>,
        scope: Option<Py<PyAny>>,
    ) {
        if let Some(scope) = scope {
            let previous = self.command.scope.entered.lock().unwrap().replace(scope);
            drop(previous);
        }
        let result = match error {
            Some(error) => Err(PyErr::from_value(error)),
            None => Ok(value.unwrap_or_else(|| py.None())),
        };
        {
            let mut completion = self.command.completion.lock().unwrap();
            if completion.result.is_some() {
                return;
            }
            completion.result = Some(result);
        }
        {
            let mut state = self.state.lock().unwrap();
            if state
                .active
                .as_ref()
                .is_some_and(|active| Arc::ptr_eq(active, &self.command))
            {
                state.active = None;
            }
        }
        self.command.finished.complete(Ok(()));
        self.command.wake.notify_all();
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Mailbox>()?;
    module.add_class::<ScopeHandle>()?;
    module.add_class::<CommandHandle>()?;
    Ok(())
}
