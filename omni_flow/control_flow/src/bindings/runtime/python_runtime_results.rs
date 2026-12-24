//! Public result/lifecycle views use the same native reducers as the executor.
use crate::python_payload::{fields_carrier, fields_from_python, result_carrier};
use crate::python_roles::PythonRequestKey;
use crate::python_runtime_activity::PythonActivityLedger;
use crate::python_runtime_codec::event_from_python;
use crate::{
    protocol::*,
    runtime::activity::{GraphLifecycle, ResultStream},
    Error, Result,
};
use pyo3::{exceptions::PyRuntimeError, prelude::*, types::PyDict};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll, Waker},
};
fn parse<T: serde::de::DeserializeOwned>(raw: &Bound<'_, PyAny>) -> PyResult<T> {
    crate::python_protocol::from_python(raw)
}
fn exception(py: Python<'_>, error: Error) -> PyErr {
    let (module, name) = match error {
        Error::Settled => ("payload", "GraphAlreadySettledError"),
        Error::Protocol(_) => ("protocol", "ProtocolInvariantError"),
        _ => ("payload", "RuntimeInvariantError"),
    };
    py.import(format!("omni_flow.control_flow.sdk.{module}").as_str())
        .and_then(|m| m.getattr(name))
        .and_then(|c| c.call1((error.to_string(),)))
        .map(PyErr::from_value)
        .unwrap_or_else(|_| PyRuntimeError::new_err(error.to_string()))
}
struct Stream {
    core: ResultStream,
    waiters: HashMap<u64, (Option<i64>, Waker)>,
    serial: u64,
}
impl Stream {
    fn wake(&mut self) -> Vec<Waker> {
        let finished = self.core.finished();
        let length = self.core.results().len();
        let ready = self
            .waiters
            .iter()
            .filter_map(|(id, (index, _))| {
                (finished || index.is_some_and(|index| length as i128 > index as i128))
                    .then_some(*id)
            })
            .collect::<Vec<_>>();
        ready
            .into_iter()
            .filter_map(|id| self.waiters.remove(&id).map(|(_, waker)| waker))
            .collect()
    }
}
fn notify(waiters: Vec<Waker>) {
    for waiter in waiters {
        waiter.wake();
    }
}
struct StreamWait {
    state: Arc<Mutex<Stream>>,
    id: u64,
    index: Option<i64>,
}
impl Future for StreamWait {
    type Output = Result<Value>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let state = self.state.lock().unwrap();
        if state.core.finished()
            || self
                .index
                .is_some_and(|index| state.core.results().len() as i128 > index as i128)
        {
            Poll::Ready(Ok(Value::Null))
        } else {
            if state
                .waiters
                .get(&self.id)
                .is_some_and(|(_, old)| old.will_wake(cx.waker()))
            {
                return Poll::Pending;
            }
            drop(state);
            let waker = cx.waker().clone();
            let mut state = self.state.lock().unwrap();
            if state.core.finished()
                || self
                    .index
                    .is_some_and(|index| state.core.results().len() as i128 > index as i128)
            {
                drop(state);
                drop(waker);
                return Poll::Ready(Ok(Value::Null));
            }
            let replaced = state.waiters.insert(self.id, (self.index, waker));
            drop(state);
            drop(replaced);
            Poll::Pending
        }
    }
}
impl Drop for StreamWait {
    fn drop(&mut self) {
        let old = self.state.lock().unwrap().waiters.remove(&self.id);
        drop(old);
    }
}
#[pyclass(name = "ResultStream", module = "omni_flow.control_flow._native")]
pub(crate) struct PythonResultStream {
    state: Arc<Mutex<Stream>>,
}
impl PythonResultStream {
    fn mutate<T>(&self, op: impl FnOnce(&mut ResultStream) -> Result<T>) -> Result<T> {
        let (result, wake) = {
            let mut state = self.state.lock().unwrap();
            let result = op(&mut state.core);
            (result, state.wake())
        };
        notify(wake);
        result
    }
}
#[pymethods]
impl PythonResultStream {
    #[new]
    fn new(request: &PythonRequestKey) -> PyResult<Self> {
        Ok(Self {
            state: Arc::new(Mutex::new(Stream {
                core: ResultStream::new(request.request.clone()),
                waiters: HashMap::new(),
                serial: 0,
            })),
        })
    }
    fn transition(
        &self,
        py: Python<'_>,
        action: &str,
        arguments: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let event = arguments
            .get_item("event")
            .ok()
            .map(|event| match event_from_python(&event)? {
                Event::ResultEnvelope(event) => Ok(event),
                _ => Err(PyRuntimeError::new_err("expected result envelope")),
            })
            .transpose()?;
        let data = arguments
            .get_item("data")
            .ok()
            .map(|data| fields_from_python(&data))
            .transpose()?;
        let scalar = PyDict::new(py);
        for pair in arguments.call_method0("items")?.try_iter()? {
            let pair = pair?;
            let key = pair.get_item(0)?;
            let name: String = key.extract()?;
            if name != "event" && name != "data" {
                scalar.set_item(key, pair.get_item(1)?)?;
            }
        }
        let args: Value = parse(scalar.as_any())?;
        enum Output {
            Frame(ResultEnvelope),
            Closing(bool),
        }
        let result = self
            .mutate(|stream| {
                let terminal = || {
                    serde_json::from_value(args["status"].clone())
                        .map_err(|e| Error::Protocol(e.to_string()))
                };
                let event = || {
                    event
                        .clone()
                        .ok_or_else(|| Error::Protocol("expected result envelope".into()))
                };
                let error = args.get("error").and_then(Value::as_str).map(str::to_owned);
                Ok(match action {
                    "emit" => Output::Frame(
                        stream.emit(
                            serde_json::from_value(args["kind"].clone())
                                .map_err(|e| Error::Protocol(e.to_string()))?,
                            data.unwrap_or_default(),
                            error,
                        )?,
                    ),
                    "accept" => Output::Frame(
                        stream.accept(event()?, args["internal"].as_bool().unwrap_or(false))?,
                    ),
                    "begin_closing" => Output::Closing(stream.begin_closing()),
                    "finish" => Output::Frame(stream.finish(terminal()?, error)?),
                    "reserve_finish" => Output::Frame(stream.reserve_finish(terminal()?, error)?),
                    "commit_finish" => Output::Frame(stream.commit_finish(event()?)?),
                    "commit_terminal_error" => {
                        Output::Frame(stream.commit_terminal_error(event()?)?)
                    }
                    _ => return Err(Error::Runtime("unknown result transition".into())),
                })
            })
            .map_err(|e| exception(py, e))?;
        match result {
            Output::Frame(event) => result_carrier(py, event),
            Output::Closing(value) => crate::python_protocol::to_python(py, &value),
        }
    }
    fn snapshot(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (frames, next, finished, state, error) = {
            let state = self.state.lock().unwrap();
            let core = &state.core;
            (
                core.results().to_vec(),
                core.next_sequence().clone(),
                core.finished(),
                format!("{:?}", core.state()).to_uppercase(),
                core.has_error(),
            )
        };
        let result = PyDict::new(py);
        result.set_item(
            "results",
            pyo3::types::PyList::new(
                py,
                frames
                    .into_iter()
                    .map(|frame| result_carrier(py, frame))
                    .collect::<PyResult<Vec<_>>>()?,
            )?,
        )?;
        result.set_item(
            "next_sequence",
            crate::python_protocol::to_python(py, &next)?,
        )?;
        result.set_item("finished", finished)?;
        result.set_item("state", state)?;
        result.set_item("has_error", error)?;
        Ok(result.into_any().unbind())
    }
    #[pyo3(signature=(index=None))]
    fn wait(&self, py: Python<'_>, index: Option<i64>) -> PyResult<Py<PyAny>> {
        let id = {
            let mut state = self.state.lock().unwrap();
            state.serial += 1;
            state.serial
        };
        crate::python_execution::future_to_python(
            py,
            StreamWait {
                state: self.state.clone(),
                id,
                index,
            },
        )
    }
}
#[pyclass(
    name = "GraphLifecycle",
    module = "omni_flow.control_flow._native"
)]
struct PythonGraphLifecycle {
    core: Mutex<GraphLifecycle>,
}
#[pymethods]
impl PythonGraphLifecycle {
    #[new]
    fn new(request: &PythonRequestKey) -> PyResult<Self> {
        Ok(Self {
            core: Mutex::new(GraphLifecycle::new(request.request.clone())),
        })
    }
    fn transition(
        &self,
        py: Python<'_>,
        activity: &PythonActivityLedger,
        stream: &PythonResultStream,
        action: &str,
        arguments: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let payload = arguments
            .get_item("payload")
            .ok()
            .filter(|value| !value.is_none())
            .map(|value| fields_from_python(&value))
            .transpose()?;
        let scalar = PyDict::new(py);
        for pair in arguments.call_method0("items")?.try_iter()? {
            let pair = pair?;
            let key = pair.get_item(0)?;
            if key.extract::<String>()? != "payload" {
                scalar.set_item(key, pair.get_item(1)?)?;
            }
        }
        let args: Value = parse(scalar.as_any())?;
        let mut settled_frame = None;
        let result = activity
            .mutate(|activity| {
                stream.mutate(|stream| {
                    let mut core = self.core.lock().unwrap();
                    // O(1) ownership exchange keeps views attached to the exact
                    // reducers without copying frames or activity maps.
                    std::mem::swap(&mut core.activity, activity);
                    std::mem::swap(&mut core.results, stream);
                    let result = (|| -> Result<Value> {
                        match action {
                            "fail" => Ok(json!(core.fail(
                                args["error"].as_str().unwrap_or("").into(),
                                payload.clone(),
                            ))),
                            "cancel" => Ok(json!(
                                core.cancel(args["reason"].as_str().unwrap_or("").into(),)
                            )),
                            "fix_terminal" => Ok(json!(core.fix_terminal())),
                            "freeze_settled" => {
                                let settled = core.freeze_settled()?;
                                settled_frame = Some(settled.terminal_result.clone());
                                Ok(json!({
                                    "request": settled.request,
                                    "terminal_status": settled.terminal_status,
                                    "terminal_result": Value::Null,
                                }))
                            }
                            "settle" => Ok(core
                                .settle_if_idle()?
                                .map(|settled| {
                                    settled_frame = Some(settled.terminal_result.clone());
                                    json!({
                                        "request": settled.request,
                                        "terminal_status": settled.terminal_status,
                                        "terminal_result": Value::Null,
                                    })
                                })
                                .unwrap_or(Value::Null)),
                            _ => Err(Error::Runtime("unknown lifecycle transition".into())),
                        }
                    })();
                    // Restore both views even when the transition returns an error.
                    std::mem::swap(&mut core.results, stream);
                    std::mem::swap(&mut core.activity, activity);
                    result
                })
            })
            .map_err(|error| exception(py, error))?;
        let result = crate::python_payload::to_py(py, &result)?;
        if let Some(frame) = settled_frame {
            result
                .bind(py)
                .set_item("terminal_result", result_carrier(py, frame)?)?;
        }
        Ok(result)
    }
    fn snapshot(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (error, payload) = {
            let core = self.core.lock().unwrap();
            (
                core.terminal_error().map(str::to_owned),
                core.terminal_error_payload().cloned(),
            )
        };
        let value = PyDict::new(py);
        value.set_item("terminal_error", error)?;
        value.set_item(
            "terminal_error_payload",
            payload
                .map(|payload| fields_carrier(py, payload))
                .transpose()?
                .unwrap_or_else(|| py.None()),
        )?;
        Ok(value.into_any().unbind())
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonResultStream>()?;
    module.add_class::<PythonGraphLifecycle>()?;
    Ok(())
}
