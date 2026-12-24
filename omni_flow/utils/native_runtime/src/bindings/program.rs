//! Serial resource-program transitions. Python owns only generator business
//! steps and argument adaptation; this Future owns progress and finalization.
use super::{business_abi::Executor, dispatch::{DispatchSender, NativeDispatchPort},
    future::{bound_cancellable_owned_future_to_python, NativeCompletionPort}};
use pyo3::{prelude::*, exceptions::PyRuntimeError};
use std::sync::Arc;

struct Program {
    advance: Arc<Py<PyAny>>,
    invoke: Arc<Py<PyAny>>,
    close: Arc<Py<PyAny>>,
    dispatcher: DispatchSender,
    executor: Option<Arc<Executor>>,
    generator: bool,
}
impl Program {
    async fn step(&self, previous: Option<PyResult<Py<PyAny>>>) -> PyResult<(bool, Py<PyAny>)> {
        let callback = self.advance.clone();
        let body = move |py: Python<'_>| {
            let (value, error) = match previous {
                Some(Ok(value)) => (value, py.None()),
                Some(Err(error)) => (py.None(), error.value(py).clone().into_any().unbind()),
                None => (py.None(), py.None()),
            };
            callback.call1(py, (value, error))?.extract(py)
        };
        let result = if let Some(executor) = &self.executor { executor.call(body) }
            else { self.dispatcher.call_value(body).map_err(PyRuntimeError::new_err)? };
        result.await.ok_or_else(|| PyRuntimeError::new_err("resource program step lost its completion"))?
    }
    async fn finish(&self) -> PyResult<()> {
        let callback = self.close.clone();
        let body = move |py: Python<'_>| callback.call0(py).map(|_| ());
        let result = if let Some(executor) = &self.executor { executor.call(body) }
            else { self.dispatcher.call_value(body).map_err(PyRuntimeError::new_err)? };
        result.await.ok_or_else(|| PyRuntimeError::new_err("resource program close lost its completion"))?
    }
    async fn run(self) -> PyResult<Py<PyAny>> {
        let mut previous = None;
        let mut exhausted = false;
        let result = loop {
            match self.step(previous.take()).await {
                Err(error) => break Err(error),
                Ok((true, value)) => { exhausted = self.generator; break Ok(value); }
                Ok((false, call)) => {
                    let invoke = self.invoke.clone();
                    let pending = self.dispatcher.call_async(
                        move |py| invoke.call1(py, (call,)), |_, value| value);
                    previous = Some(match pending {
                        Ok(pending) => pending.result.await.unwrap_or_else(||
                            Err(PyRuntimeError::new_err("resource operation lost its completion"))),
                        Err(error) => Err(PyRuntimeError::new_err(error)),
                    });
                }
            }
        };
        if !exhausted {
            if let Err(cleanup) = self.finish().await {
                if let Err(original) = result {
                    super::python::with_python(|py| {
                        let _ = cleanup.value(py).setattr("__context__", original.value(py));
                    });
                }
                return Err(cleanup);
            }
        }
        result
    }
}

#[pyfunction]
#[pyo3(signature=(*,event_loop,port,dispatcher,advance,invoke,close,generator,executor=None))]
fn run_resource_program_async(py: Python<'_>, event_loop: Py<PyAny>, port: &NativeCompletionPort,
    dispatcher: &NativeDispatchPort, advance: Py<PyAny>, invoke: Py<PyAny>, close: Py<PyAny>,
    generator: bool, executor: Option<Py<PyAny>>) -> PyResult<Py<PyAny>> {
    let executor = executor.map(|value| Executor::import(value.bind(py))).transpose()?;
    let body = Program {advance: Arc::new(advance), invoke: Arc::new(invoke), close: Arc::new(close),
        dispatcher: dispatcher.sender()?, executor, generator};
    // Observer cancellation cannot interrupt bookkeeping after an accepted
    // mutation. Domain cancellation still fences admission at the real owner.
    bound_cancellable_owned_future_to_python(py, event_loop, port, body.run(),
        |value,_| Ok(value), |error| error, || Ok(()), Arc::new(|| {}))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(run_resource_program_async, module)?)
}
