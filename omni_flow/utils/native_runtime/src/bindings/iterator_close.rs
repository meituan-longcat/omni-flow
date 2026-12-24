//! A finalizer continuation on the accepted parent's existing Python loop.
//! The parent keeps its original dispatcher/loop activity until this physical
//! receipt returns. No dispatcher, task executor or resource ledger is created.
use super::future::{
    bound_cancellable_owned_future_to_python_with_priority, bound_future_to_python,
    NativeCompletionPort, OwnerCancelPriority,
};
use crate::bindings::python::PythonBoundary as _;
use crate::promise::{promise, Resolver};
use pyo3::{
    exceptions::{PyRuntimeError, PyTypeError},
    prelude::*,
};
use std::sync::{Arc, Mutex};

fn actual_close(py: Python<'_>, iterator: &Py<PyAny>) -> PyResult<Py<PyAny>> {
    let close = iterator.getattr(py, "aclose")?;
    // Built-in asyncgen.aclose is a C method returning async_generator_athrow.
    // Custom callbacks must declare their actual asynchronous body.
    let builtin = py
        .import("inspect")?
        .call_method1("isasyncgen", (iterator,))?
        .is_truthy()?;
    if !builtin
        && !py
            .import("omni_flow.utils.native_runtime.callbacks")?
            .call_method1("is_async_coroutine_callable", (close.bind(py),))?
            .is_truthy()?
    {
        return Err(PyTypeError::new_err("iterator aclose must be an async function; synchronous generator close belongs to its business worker"));
    }
    Ok(close)
}
#[pyclass(frozen)]
struct CloseBody {
    pid: u32,
    iterator: Option<Py<PyAny>>,
}
#[pymethods]
impl CloseBody {
    fn __call__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if self.pid != std::process::id() {
            return Err(PyRuntimeError::new_err(
                "iterator close inherited across fork",
            ));
        }
        // Gate/task-factory callbacks can mutate the actual callable type.
        actual_close(py, self.iterator.as_ref().unwrap())?.call0(py)
    }
}
#[pyclass(frozen)]
struct CloseCompletion {
    pid: u32,
    complete: Mutex<Option<Resolver<PyResult<Py<PyAny>>>>>,
}
#[pymethods]
impl CloseCompletion {
    fn __call__(&self, py: Python<'_>, task: &Bound<'_, PyAny>) -> PyResult<()> {
        if self.pid != std::process::id() {
            return Err(PyRuntimeError::new_err(
                "iterator close inherited across fork",
            ));
        }
        let complete = self.complete.lock().unwrap().take();
        if let Some(complete) = complete {
            // The actual business Task has physically returned. Extract and
            // publish outside locks; its exception object is preserved.
            let result = task.call_method0("result").map(Bound::unbind);
            py.without_gil(move || {
                complete.resolve(result);
            });
        }
        Ok(())
    }
}
#[pyfunction]
#[pyo3(signature=(iterator, event_loop, port))]
fn close_async_iterator_async(
    py: Python<'_>,
    iterator: Py<PyAny>,
    event_loop: Py<PyAny>,
    port: &NativeCompletionPort,
) -> PyResult<Py<PyAny>> {
    let running = py.import("asyncio")?.call_method0("get_running_loop")?;
    if running.as_ptr() != event_loop.as_ptr() {
        return Err(PyRuntimeError::new_err(
            "iterator close requires its calling owner loop",
        ));
    }
    actual_close(py, &iterator)?;
    // Both native subscriptions are admitted before creating the actual Task.
    // The existing port transports this startup gate and physical receipt.
    let (start, started) = promise();
    let gate = bound_future_to_python(
        py,
        event_loop.clone_ref(py),
        port,
        async move {
            started
                .await
                .ok_or_else(|| "iterator close was not admitted".to_owned())
        },
        |(), py| Ok(py.None()),
        PyRuntimeError::new_err,
        || Ok(()),
    )?;
    let (complete, completed) = promise();
    let completion = Py::new(
        py,
        CloseCompletion {
            pid: std::process::id(),
            complete: Mutex::new(Some(complete)),
        },
    )?;
    let body = Py::new(
        py,
        CloseBody {
            pid: std::process::id(),
            iterator: Some(iterator),
        },
    )?;
    // asyncio keeps only weak references to Tasks. The existing native frame
    // must retain this exact business Task while its private awaitables are
    // pending; a Promise alone does not keep the Python execution alive.
    let task_owner = Arc::new(Mutex::new(None::<Py<PyAny>>));
    let physical_task = task_owner.clone();
    bound_cancellable_owned_future_to_python_with_priority(
        py,
        event_loop,
        port,
        async move {
            let outcome = completed
                .await
                .ok_or_else(|| PyRuntimeError::new_err("iterator close completion was lost"));
            let task = physical_task.lock().unwrap().take();
            // A Task/context destructor may reenter this or another extension.
            // The original frame drops its sole ownership outside the lock,
            // before publishing the terminal receipt to its parent.
            drop(task);
            outcome?
        },
        |value, _py| Ok(value),
        |error| error,
        move || {
            super::python::with_python(|py| {
                let calls = py.import("omni_flow.utils.native_runtime.calls")?;
                let coroutine = calls.call_method1("invoke_iterator_close", (body, gate))?;
                let task = match calls.call_method1("create_callback_task", (&coroutine,)) {
                    Ok(task) => task,
                    Err(error) => {
                        let _ = coroutine.call_method0("close");
                        return Err(error);
                    }
                };
                let replaced = task_owner.lock().unwrap().replace(task.clone().unbind());
                drop(replaced);
                if let Err(error) = task.call_method1("add_done_callback", (completion,)) {
                    // Actual aclose is still behind the native startup gate.
                    let _ = task.call_method0("cancel");
                    return Err(error);
                }
                start.resolve(());
                Ok(())
            })
        },
        Arc::new(|| {}),
        OwnerCancelPriority::FailureFirst,
    )
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(close_async_iterator_async, module)?)
}

// An inherited callback must never acquire a possibly locked parent promise
// or decref the business source while unwinding child interpreter state.
impl Drop for CloseCompletion {
    fn drop(&mut self) {
        if self.pid != std::process::id() {
            std::mem::forget(
                self.complete
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner())
                    .take(),
            );
        }
    }
}
impl Drop for CloseBody {
    fn drop(&mut self) {
        if self.pid != std::process::id() {
            std::mem::forget(self.iterator.take());
        }
    }
}
