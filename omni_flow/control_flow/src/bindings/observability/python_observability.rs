//! Native observability bindings. Python only supplies application/context data.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::observability::profiler::{
    ProcessProfiler, ProfileAdapter, ProfileInstance, ProfileOptions,
};
use crate::observability::recorder::RequestOperation;
use crate::observability::trace::RequestTraceRecorder;
use crate::observability::{
    self as obs, collector, config, report, Aggregator, Span, SpanKey, StatSnapshot,
    TimelineRecorder,
};
use crate::python_discovery::NativeServiceRegistry;
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::{json, Value};
use std::sync::{
    atomic::Ordering,
    Arc, Mutex,
};
use std::time::Duration;
fn parse<T: DeserializeOwned>(v: Value) -> PyResult<T> {
    serde_json::from_value(v).map_err(|e| PyValueError::new_err(e.to_string()))
}
#[path = "python_timeline_events.rs"]
mod events;
#[path = "python_timeline_statistics.rs"]
mod statistics;
#[path = "python_timeline_values.rs"]
pub(crate) mod values;
use events::{NativeSpan, NativeSpanKey};
use statistics::{NativeRunningStat, NativeStatSnapshot, NativeTDigest, NativeWindowedStat};
fn encode(v: impl Serialize) -> PyResult<Value> {
    serde_json::to_value(v).map_err(|e| PyValueError::new_err(e.to_string()))
}
fn output(
    py: Python<'_>,
    work: impl FnOnce() -> PyResult<Value> + pyo3::marker::Ungil,
) -> PyResult<Py<PyAny>> {
    let value = py.without_gil(work)?;
    values::output(py, &value)
}
fn field<T: DeserializeOwned>(a: &Value, name: &str) -> PyResult<T> {
    parse(
        a.get(name)
            .cloned()
            .ok_or_else(|| PyValueError::new_err(format!("missing {name}")))?,
    )
}
fn string<'a>(a: &'a Value, name: &str) -> &'a str {
    a.get(name).and_then(Value::as_str).unwrap_or("")
}
fn optional<'a>(a: &'a Value, name: &str) -> Option<&'a str> {
    a.get(name).and_then(Value::as_str)
}
fn float_value(v: &Value) -> Option<f64> {
    match v {
        Value::Number(_) | Value::Object(_) => obs::float::number(v),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}
#[path="python_profiler_service.rs"]
mod profiler_service;
struct TorchAdapter;
struct TorchProfile {
    object: Arc<Py<PyAny>>,
}
impl ProfileAdapter for TorchAdapter {
    fn cuda_available(&self) -> Result<bool, String> {
        omni_native_runtime::bindings::python::with_python(|py| {
            py.import("torch")?
                .getattr("cuda")?
                .call_method0("is_available")?
                .extract()
        })
        .map_err(|e: PyErr| e.to_string())
    }
    fn prepare(&self, activities: &[String]) -> Result<Box<dyn ProfileInstance>, String> {
        self.prepare_with_options(activities, &ProfileOptions::default())
    }
    fn prepare_with_options(
        &self,
        activities: &[String],
        options: &ProfileOptions,
    ) -> Result<Box<dyn ProfileInstance>, String> {
        omni_native_runtime::bindings::python::with_python(|py| -> PyResult<Box<dyn ProfileInstance>> {
            use pyo3::types::{PyDict, PyList};
            let torch = py.import("torch")?;
            let profiler = torch.getattr("profiler")?;
            let activity = profiler.getattr("ProfilerActivity")?;
            let values = PyList::empty(py);
            for item in activities {
                values.append(activity.getattr(if item == "CPU" { "CPU" } else { "CUDA" })?)?;
            }
            let experimental_kwargs = PyDict::new(py);
            experimental_kwargs.set_item("profile_all_threads", true)?;
            let experimental = torch
                .getattr("_C")?
                .getattr("_profiler")?
                .getattr("_ExperimentalConfig")?
                .call((), Some(&experimental_kwargs))?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("activities", values)?;
            kwargs.set_item("with_stack", options.with_stack)?;
            kwargs.set_item("record_shapes", options.record_shapes)?;
            kwargs.set_item("profile_memory", options.profile_memory)?;
            kwargs.set_item("experimental_config", experimental)?;
            let profile = profiler.getattr("profile")?.call((), Some(&kwargs))?;
            Ok(Box::new(TorchProfile {
                object: Arc::new(profile.unbind()),
            }))
        })
        .map_err(|e| e.to_string())
    }
}
impl ProfileInstance for TorchProfile {
    fn boundary_handle(&self) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
        Some(self.object.clone())
    }
    fn start(&mut self) -> Result<(), String> {
        omni_native_runtime::bindings::python::with_python(|py| self.object.call_method0(py, "start").map(|_| ()))
            .map_err(|e| e.to_string())
    }
    fn stop(&mut self) -> Result<(), String> {
        omni_native_runtime::bindings::python::with_python(|py| self.object.call_method0(py, "stop").map(|_| ()))
            .map_err(|e| e.to_string())
    }
    fn export(&mut self, path: &str) -> Result<(), String> {
        omni_native_runtime::bindings::python::with_python(|py| {
            self.object
                .call_method1(py, "export_chrome_trace", (path,))
                .map(|_| ())
        })
        .map_err(|e| e.to_string())
    }
}
#[pyclass(
    name = "NativeProcessProfiler",
    module = "omni_flow.control_flow._native"
)]
struct NativeProcessProfiler {
    profiler: Option<ProcessProfiler>,
}
#[pymethods]
impl NativeProcessProfiler {
    #[new]
    fn new() -> Self {
        Self {
            profiler: Some(ProcessProfiler::new(Arc::new(TorchAdapter))),
        }
    }
    fn control(&self, py: Python<'_>, body: &Bound<'_, PyAny>, role: &str) -> PyResult<Py<PyAny>> {
        let body = values::input(body)?;
        output(py, || {
            encode(self.profiler.as_ref().unwrap().control(body, role.into()))
        })
    }
    fn control_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        body:&Bound<'_,PyAny>,role:String)->PyResult<Py<PyAny>> {
        let body=values::input(body)?;let profiler=self.profiler.as_ref().unwrap().clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {Ok::<_,PyErr>(profiler.control_async(body,role).await)},
            |value,py|values::output(py,&value),|error|error,||Ok(()))
    }
    /// Export the same original profiler worker; no new dispatcher, timer or
    /// lifetime owner is constructed by the cross-extension capability.
    fn export_native_service<'py>(&self,py:Python<'py>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        use omni_native_runtime::{service_abi::{CAPSULE_NAME,ExportedService},bindings::service_abi::drop_capsule_service};
        let service=Arc::new(profiler_service::ProfilerService(self.profiler.as_ref().unwrap().clone()));
        pyo3::types::PyCapsule::new_with_destructor(py,ExportedService::new(service),
            Some(CAPSULE_NAME.to_owned()),|service,_|drop_capsule_service(service))
    }
    #[getter]
    fn worker_started(&self) -> bool {
        self.profiler.as_ref().unwrap().worker_started()
    }
    fn profile(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        let handle = py.without_gil(|| self.profiler.as_ref().unwrap().boundary_handle());
        handle
            .and_then(|handle| handle.downcast::<Py<PyAny>>().ok())
            .map(|handle| handle.clone_ref(py))
    }
    #[pyo3(signature=(profile,session,result))]
    fn seed(
        &self,
        py: Python<'_>,
        profile: Py<PyAny>,
        session: Option<String>,
        result: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let result = values::input(result)?;
        let profile = Box::new(TorchProfile {
            object: Arc::new(profile),
        });
        py.without_gil(|| {
            self.profiler
                .as_ref()
                .unwrap()
                .seed(profile, session, result)
        });
        Ok(())
    }
    fn close(&self, py: Python<'_>) {
        py.without_gil(|| self.profiler.as_ref().unwrap().close());
    }
}
impl Drop for NativeProcessProfiler {
    fn drop(&mut self) {
        let profiler = self.profiler.take();
        omni_native_runtime::bindings::python::with_python(|py| py.without_gil(move || drop(profiler)));
    }
}
#[pyfunction]
#[pyo3(signature=(operation,input=None))]
fn timeline_config(
    py: Python<'_>,
    operation: &str,
    input: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let a = input
        .map(values::input)
        .transpose()?
        .unwrap_or_else(|| json!({}));
    output(py, || {
        let v = match operation {
            "apply" => json!(config::apply(a.get("config"), a.get("global_config"))),
            "resolve_enabled" => json!(config::resolve_enabled(
                a.get("config"),
                a.get("global_config")
            )),
            "is_enabled" => json!(config::is_enabled()),
            "is_trace" => json!(config::is_trace()),
            "set_trace" => {
                config::set_trace(a.get("value").is_some_and(config::value_truthy));
                Value::Null
            }
            "set_request_trace_limits" => {
                config::set_request_trace_limits(
                    field(&a, "max_traces")?,
                    field(&a, "max_spans_per_trace")?,
                );
                Value::Null
            }
            "request_trace_enabled" => json!(config::request_trace_enabled()),
            "request_trace_limits" => json!(config::request_trace_limits()),
            "set_enabled" => {
                config::set_enabled(a.get("value").is_some_and(config::value_truthy));
                Value::Null
            }
            "set_request_trace_enabled" => {
                config::set_request_trace_enabled(a.get("value").is_some_and(config::value_truthy));
                Value::Null
            }
            "flush_interval_sec" => json!(config::flush_interval_sec()),
            "windows_sec" => json!(config::windows_sec()),
            "tdigest_delta" => json!(config::tdigest_delta()),
            "now" => json!(obs::monotonic_now()),
            "wall_now" => json!(obs::wall_now()),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown timeline config operation {operation}"
                )))
            }
        };
        encode(v)
    })
}
#[pyclass(
    name = "NativeTimelineRecorder",
    subclass,
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct NativeTimelineRecorder {
    pub(crate) recorder: TimelineRecorder,
    operations: Mutex<std::collections::HashMap<u64, RequestOperation>>,
    next_operation: std::sync::atomic::AtomicU64,
}
#[pymethods]
impl NativeTimelineRecorder {
    #[getter]
    fn role(&self) -> &str {
        self.recorder.role()
    }
    #[getter]
    fn capture_epoch(&self) -> u64 {
        self.recorder.capture_epoch()
    }
    fn start(&self, py: Python<'_>) {
        py.without_gil(|| self.recorder.start());
    }
    fn stop(&self, py: Python<'_>) {
        py.without_gil(|| self.recorder.stop());
        self.recorder.aggregator().set_submit_hook(None);
    }
    fn enabled(&self) -> bool {
        config::is_enabled()
    }
    #[staticmethod]
    fn now() -> f64 {
        obs::monotonic_now()
    }
    fn worker_identity(&self, py: Python<'_>) -> Option<String> {
        py.without_gil(|| self.recorder.aggregator().worker_identity())
    }
    fn worker_alive(&self, py: Python<'_>, identity: &str) -> bool {
        py.without_gil(|| self.recorder.aggregator().worker_alive(identity))
    }
    fn session_ids(&self, py: Python<'_>) -> Vec<String> {
        py.without_gil(|| self.recorder.session_ids())
    }
    fn flush(&self, py: Python<'_>) {
        py.without_gil(|| self.recorder.aggregator().flush());
    }
    fn submit_span(&self, py: Python<'_>, span: &NativeSpan) -> PyResult<()> {
        let span = span.span(py)?;
        py.without_gil(|| self.recorder.aggregator().submit(span));
        Ok(())
    }
    #[pyo3(signature=(key,*,remote_send_wall=None,arrive_wall=None))]
    fn open_span(
        &self,
        py: Python<'_>,
        key: &NativeSpanKey,
        remote_send_wall: Option<f64>,
        arrive_wall: Option<f64>,
    ) {
        py.without_gil(|| {
            self.recorder
                .open_span(key.key.clone(), remote_send_wall, arrive_wall)
        });
    }
    #[pyo3(signature=(key,tag,*,attrs=None,ts=None))]
    fn record(
        &self,
        py: Python<'_>,
        key: &NativeSpanKey,
        tag: &str,
        attrs: Option<&Bound<'_, PyAny>>,
        ts: Option<f64>,
    ) -> PyResult<()> {
        if !config::is_enabled() {
            return Ok(());
        }
        let attrs = attrs
            .filter(|value| !value.is_none())
            .map(|value| parse(values::input(value)?))
            .transpose()?;
        py.without_gil(|| self.recorder.record(key.key.clone(), tag, attrs, ts));
        Ok(())
    }
    #[pyo3(signature=(key,*,ts=None))]
    fn record_activate(&self, py: Python<'_>, key: &NativeSpanKey, ts: Option<f64>) {
        py.without_gil(|| self.recorder.record_activate_at(key.key.clone(), ts));
    }
    fn record_value(
        &self,
        py: Python<'_>,
        key: &NativeSpanKey,
        name: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.record_value_repeated(py, key, name, value, 1)
    }
    fn record_value_repeated(
        &self,
        py: Python<'_>,
        key: &NativeSpanKey,
        name: &str,
        value: &Bound<'_, PyAny>,
        count: i64,
    ) -> PyResult<()> {
        if !config::is_enabled() {
            return Ok(());
        }
        if let Some(value) = float_value(&values::input(value)?) {
            py.without_gil(|| {
                self.recorder
                    .record_value_repeated(key.key.clone(), name, value, count)
            });
        }
        Ok(())
    }
    fn close_span(&self, py: Python<'_>, key: &NativeSpanKey) {
        py.without_gil(|| self.recorder.close_span(&key.key));
    }
    fn discard_span(&self, py: Python<'_>, key: &NativeSpanKey) {
        py.without_gil(|| self.recorder.discard_span(&key.key));
    }
    #[pyo3(signature=(key,*,attrs=None))]
    fn begin_compute_span(
        &self,
        py: Python<'_>,
        key: &NativeSpanKey,
        attrs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let attrs = match attrs {
            Some(value) if !value.is_none() => {
                match values::input(value)? {
                    Value::Object(map) => Some(map),
                    _ => return Err(PyValueError::new_err("attrs must be a mapping")),
                }
            }
            _ => None,
        };
        py.without_gil(|| self.recorder.begin_compute_span(key.key.clone(), attrs));
        Ok(())
    }
    fn end_compute_span(&self, py: Python<'_>, key: &NativeSpanKey, expected_epoch: u64) {
        py.without_gil(|| self.recorder.end_compute_span(&key.key, expected_epoch));
    }
    #[pyo3(signature=(trace_id,gc_id,*,session_id="",request_id=""))]
    fn enable_request_trace(
        &self,
        py: Python<'_>,
        trace_id: &str,
        gc_id: &str,
        session_id: &str,
        request_id: &str,
    ) -> bool {
        py.without_gil(|| {
            self.recorder
                .enable_request_trace(trace_id, gc_id, session_id, request_id)
        })
    }
    fn request_trace_summaries(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        output(py, || encode(self.recorder.request_trace_summaries()))
    }
    #[pyo3(signature=(max_age_sec=300.0))]
    fn reap_stale(&self, py: Python<'_>, max_age_sec: f64) -> usize {
        py.without_gil(|| self.recorder.reap_stale(max_age_sec))
    }
    #[pyo3(signature=(session,*,request_timeline=true))]
    fn begin_profile_session(&self, py: Python<'_>, session: &str, request_timeline: bool) {
        py.without_gil(|| {
            self.recorder
                .begin_profile_session(session, request_timeline)
        });
    }
    fn profile_status(&self, py: Python<'_>, session: &str) -> PyResult<Py<PyAny>> {
        output(py, || Ok(self.recorder.profile_status(session)))
    }
    fn diagnostics(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        output(py, || Ok(self.recorder.diagnostics()))
    }
    #[pyo3(signature=(*,gc_id="",role,to_node,activation_id,or_group="",framework_meta=None,request_key=None))]
    fn on_inbound_arrive(
        &self,
        py: Python<'_>,
        gc_id: &str,
        role: &str,
        to_node: &str,
        activation_id: &str,
        or_group: &str,
        framework_meta: Option<&Bound<'_, PyAny>>,
        request_key: Option<&crate::python_roles::PythonRequestKey>,
    ) -> PyResult<Option<NativeSpanKey>> {
        let key = if let Some(request) = request_key {
            SpanKey::for_request(&request.request, role, to_node, activation_id, or_group)
        } else {
            SpanKey {
                gc_id: gc_id.into(),
                role: role.into(),
                node: to_node.into(),
                activation_id: activation_id.into(),
                or_group: or_group.into(),
                session_id: String::new(),
            }
        };
        let metadata = framework_meta.map(values::input).transpose()?;
        Ok(py
            .without_gil(|| self.recorder.on_inbound_arrive(key, metadata.as_ref()))
            .map(|key| NativeSpanKey { key }))
    }
    fn request_trace(&self, py: Python<'_>, trace_id: &str) -> PyResult<Py<PyAny>> {
        let trace = py.without_gil(|| self.recorder.request_trace(trace_id));
        events::trace_output(py, trace)
    }
    fn active_spans(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let spans = py.without_gil(|| self.recorder.active_spans());
        let result = pyo3::types::PyDict::new(py);
        for span in spans {
            let key = Py::new(
                py,
                NativeSpanKey {
                    key: span.span_key.clone(),
                },
            )?;
            result.set_item(key, Py::new(py, NativeSpan::from_span(py, span)?)?)?;
        }
        Ok(result.into_any().unbind())
    }
    #[pyo3(signature=(session=None))]
    fn snapshot(&self, py: Python<'_>, session: Option<&str>) -> PyResult<NativeStatSnapshot> {
        let value = py.without_gil(|| self.recorder.snapshot(session));
        NativeStatSnapshot::from_snapshot(py, value)
    }
    #[pyo3(signature=(session=None))]
    fn end_profile_session(
        &self,
        py: Python<'_>,
        session: Option<&str>,
    ) -> PyResult<NativeStatSnapshot> {
        let value = py.without_gil(|| self.recorder.end_profile_session(session));
        NativeStatSnapshot::from_snapshot(py, value)
    }
    #[pyo3(signature=(callback=None))]
    fn set_submit_hook(&self, callback: Option<Py<PyAny>>) {
        self.recorder
            .aggregator()
            .set_submit_hook(callback.map(|callback| {
                Arc::new(move |span| {
                    omni_native_runtime::bindings::python::with_python(|py| {
                        match NativeSpan::from_span(py, span)
                            .and_then(|span| callback.call1(py, (Py::new(py, span)?,)))
                        {
                            Ok(_) => (),
                            Err(error) => error.print(py),
                        }
                    });
                }) as Arc<dyn Fn(Span) + Send + Sync>
            }));
    }
    #[new]
    fn new(role: &str) -> Self {
        Self {
            recorder: TimelineRecorder::new(role),
            operations: Mutex::new(std::collections::HashMap::new()),
            next_operation: std::sync::atomic::AtomicU64::new(0),
        }
    }
    #[pyo3(signature=(operation,input=None))]
    fn call(
        &self,
        py: Python<'_>,
        operation: &str,
        input: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let a = input
            .map(values::input)
            .transpose()?
            .unwrap_or_else(|| json!({}));
        output(py, || {
            let r = &self.recorder;
            let key = || field::<SpanKey>(&a, "key");
            let v = match operation {
                "start" => {
                    r.start();
                    Value::Null
                }
                "stop" => {
                    r.stop();
                    Value::Null
                }
                "role" => json!(r.role()),
                "worker_identity" => json!(r.aggregator().worker_identity()),
                "worker_alive" => json!(r.aggregator().worker_alive(string(&a, "identity"))),
                "submit_span" => {
                    r.aggregator().submit(field(&a, "span")?);
                    Value::Null
                }
                "capture_epoch" => json!(r.capture_epoch()),
                "active_spans" => json!(r.active_spans()),
                "session_ids" => json!(r.session_ids()),
                "discard_span" => {
                    r.discard_span(&key()?);
                    Value::Null
                }
                "begin_request_operation" => {
                    let request = field(&a, "request")?;
                    let guard = r.request_operation(
                        &request,
                        string(&a, "node"),
                        a.get("expected_epoch").and_then(Value::as_u64),
                    );
                    let id = self.next_operation.fetch_add(1, Ordering::Relaxed);
                    let key = guard.key.clone();
                    self.operations.lock().unwrap().insert(id, guard);
                    json!({"operation_id":id,"key":key})
                }
                "end_request_operation" => {
                    self.operations
                        .lock()
                        .unwrap()
                        .remove(&field::<u64>(&a, "operation_id")?);
                    Value::Null
                }
                "open_span" => {
                    r.open_span(
                        key()?,
                        a.get("remote_send_wall").and_then(obs::float::number),
                        a.get("arrive_wall").and_then(obs::float::number),
                    );
                    Value::Null
                }
                "record" => {
                    r.record(
                        key()?,
                        string(&a, "tag"),
                        a.get("attrs")
                            .filter(|v| !v.is_null())
                            .cloned()
                            .map(parse)
                            .transpose()?,
                        a.get("ts").and_then(obs::float::number),
                    );
                    Value::Null
                }
                "record_activate" => {
                    r.record_activate_at(key()?, a.get("ts").and_then(obs::float::number));
                    Value::Null
                }
                "record_value" | "record_value_repeated" => {
                    if let Some(value) = a.get("value").and_then(float_value) {
                        r.record_value_repeated(
                            key()?,
                            string(&a, "name"),
                            value,
                            a.get("count").and_then(Value::as_i64).unwrap_or(1),
                        );
                    }
                    Value::Null
                }
                "close_span" => {
                    r.close_span(&key()?);
                    Value::Null
                }
                "on_inbound_arrive" => json!(r.on_inbound_arrive(key()?, a.get("framework_meta"))),
                "enable_request_trace" => json!(r.enable_request_trace(
                    string(&a, "trace_id"),
                    string(&a, "gc_id"),
                    string(&a, "session_id"),
                    string(&a, "request_id")
                )),
                "request_trace" => json!(r.request_trace(string(&a, "trace_id"))),
                "request_trace_summaries" => json!(r.request_trace_summaries()),
                "reap_stale" => json!(r.reap_stale(
                    a.get("max_age_sec")
                        .and_then(obs::float::number)
                        .unwrap_or(300.0)
                )),
                "begin_profile_session" => {
                    r.begin_profile_session(
                        string(&a, "session"),
                        a.get("request_timeline").is_none_or(config::value_truthy),
                    );
                    Value::Null
                }
                "end_profile_session" => json!(r.end_profile_session(optional(&a, "session"))),
                "profile_status" => r.profile_status(string(&a, "session")),
                "diagnostics" => r.diagnostics(),
                "snapshot" => json!(r.snapshot(optional(&a, "session"))),
                "handle_dump" => collector::handle_dump(
                    r,
                    optional(&a, "role").unwrap_or(r.role()),
                    optional(&a, "instance_id"),
                    a.get("body").unwrap_or(&Value::Null),
                ),
                "handle_ctrl" => collector::handle_ctrl(
                    r,
                    optional(&a, "role").unwrap_or(r.role()),
                    optional(&a, "instance_id"),
                    a.get("body").unwrap_or(&Value::Null),
                ),
                "handle_request_trace" => collector::handle_request_trace(
                    r,
                    optional(&a, "role").unwrap_or(r.role()),
                    optional(&a, "instance_id"),
                    a.get("body").unwrap_or(&Value::Null),
                ),
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown timeline recorder operation {operation}"
                    )))
                }
            };
            encode(v)
        })
    }
}
#[pyclass(
    name = "NativeRequestTraceRecorder",
    module = "omni_flow.control_flow._native"
)]
struct NativeRequestTraceRecorder {
    recorder: RequestTraceRecorder,
}
#[pymethods]
impl NativeRequestTraceRecorder {
    #[pyo3(signature=(trace_id,gc_id,*,session_id="",request_id=""))]
    fn enable(
        &self,
        py: Python<'_>,
        trace_id: &str,
        gc_id: &str,
        session_id: &str,
        request_id: &str,
    ) -> bool {
        py.without_gil(|| {
            self.recorder
                .enable(trace_id, gc_id, session_id, request_id)
        })
    }
    #[pyo3(signature=(gc_id,*,session_id=""))]
    fn is_enabled(&self, py: Python<'_>, gc_id: &str, session_id: &str) -> bool {
        py.without_gil(|| self.recorder.is_enabled(gc_id, session_id))
    }
    fn clear(&self, py: Python<'_>) {
        py.without_gil(|| self.recorder.clear());
    }
    fn request_for(&self, py: Python<'_>, trace_id: &str) -> Option<(String, String)> {
        py.without_gil(|| self.recorder.request_for(trace_id))
    }
    fn capture(&self, py: Python<'_>, span: &NativeSpan) -> PyResult<()> {
        let span = span.span(py)?;
        py.without_gil(|| self.recorder.capture(span));
        Ok(())
    }
    #[pyo3(signature=(trace_id,*,active_spans=None))]
    fn dump(
        &self,
        py: Python<'_>,
        trace_id: &str,
        active_spans: Option<Vec<Py<NativeSpan>>>,
    ) -> PyResult<Py<PyAny>> {
        let spans = active_spans
            .unwrap_or_default()
            .into_iter()
            .map(|span| span.borrow(py).span(py))
            .collect::<PyResult<Vec<_>>>()?;
        let trace = py.without_gil(|| self.recorder.dump(trace_id, spans));
        events::trace_output(py, trace)
    }
    fn summaries(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        output(py, || encode(self.recorder.summaries()))
    }
    fn diagnostics(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        output(py, || Ok(self.recorder.diagnostics()))
    }
    #[new]
    #[pyo3(signature=(role,max_traces=128,max_spans_per_trace=8192))]
    fn new(role: &str, max_traces: usize, max_spans_per_trace: usize) -> Self {
        Self {
            recorder: RequestTraceRecorder::new(role, max_traces, max_spans_per_trace),
        }
    }
    #[pyo3(signature=(operation,input=None))]
    fn call(
        &self,
        py: Python<'_>,
        operation: &str,
        input: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let a = input
            .map(values::input)
            .transpose()?
            .unwrap_or_else(|| json!({}));
        output(py, || {
            let r = &self.recorder;
            let v = match operation {
                "enable" => json!(r.enable(
                    string(&a, "trace_id"),
                    string(&a, "gc_id"),
                    string(&a, "session_id"),
                    string(&a, "request_id")
                )),
                "is_enabled" => json!(r.is_enabled(string(&a, "gc_id"), string(&a, "session_id"))),
                "clear" => {
                    r.clear();
                    Value::Null
                }
                "request_for" => json!(r.request_for(string(&a, "trace_id"))),
                "capture" => {
                    r.capture(field(&a, "span")?);
                    Value::Null
                }
                "dump" => json!(r.dump(
                    string(&a, "trace_id"),
                    a.get("active_spans")
                        .cloned()
                        .map(parse::<Vec<Span>>)
                        .transpose()?
                        .unwrap_or_default()
                )),
                "summaries" => json!(r.summaries()),
                "diagnostics" => r.diagnostics(),
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown trace operation {operation}"
                    )))
                }
            };
            encode(v)
        })
    }
}
#[pyclass(
    name = "NativeAggregator",
    module = "omni_flow.control_flow._native"
)]
struct NativeAggregator {
    agg: Option<Aggregator>,
}
#[pymethods]
impl NativeAggregator {
    #[new]
    #[pyo3(signature=(flush_interval=None,windows=None,bucket_sec=10,max_pending=4096))]
    fn new(
        flush_interval: Option<f64>,
        windows: Option<Vec<i64>>,
        bucket_sec: i64,
        max_pending: usize,
    ) -> PyResult<Self> {
        if bucket_sec <= 0 {
            return Err(PyValueError::new_err("bucket_sec must be positive"));
        }
        Ok(Self {
            agg: Some(Aggregator::new(
                flush_interval.unwrap_or_else(config::flush_interval_sec),
                windows.unwrap_or_else(config::windows_sec),
                bucket_sec,
                max_pending,
            )),
        })
    }
    fn start(&self, py: Python<'_>) {
        py.without_gil(|| self.agg.as_ref().unwrap().start());
    }
    fn stop(&self, py: Python<'_>) {
        py.without_gil(|| self.agg.as_ref().unwrap().stop());
        self.agg.as_ref().unwrap().set_absorb_hook(None);
    }
    fn flush(&self, py: Python<'_>) {
        py.without_gil(|| self.agg.as_ref().unwrap().flush());
    }
    fn submit(&self, py: Python<'_>, span: &Bound<'_, PyAny>) -> PyResult<()> {
        let span = span.extract::<PyRef<'_, NativeSpan>>()?.span(py)?;
        py.without_gil(|| self.agg.as_ref().unwrap().submit(span));
        Ok(())
    }
    fn snapshot(&self, py: Python<'_>) -> PyResult<NativeStatSnapshot> {
        let snapshot = py.without_gil(|| self.agg.as_ref().unwrap().snapshot());
        NativeStatSnapshot::from_snapshot(py, snapshot)
    }
    fn diagnostics(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        values::output(py, &encode(self.agg.as_ref().unwrap().diagnostics())?)
    }
    fn absorb(&self, py: Python<'_>, name: &str, value: f64, wall: f64) {
        py.without_gil(|| self.agg.as_ref().unwrap().absorb(name, value, wall));
    }
    #[pyo3(signature=(callback=None))]
    fn set_absorb_hook(&self, callback: Option<Py<PyAny>>) {
        let hook = callback.map(|callback| {
            Arc::new(move |name: &str, value: f64, wall: f64| {
                if let Err(error) = omni_native_runtime::bindings::python::with_python(|py| callback.call1(py, (name, value, wall))) {
                    eprintln!("timeline absorb hook: {error}");
                }
            }) as Arc<dyn Fn(&str, f64, f64) + Send + Sync>
        });
        self.agg.as_ref().unwrap().set_absorb_hook(hook);
    }
}
impl Drop for NativeAggregator {
    fn drop(&mut self) {
        let agg = self.agg.take();
        omni_native_runtime::bindings::python::with_python(|py| py.without_gil(move || drop(agg)));
    }
}
#[pyfunction]
#[pyo3(signature=(operation,input=None))]
fn timeline_operation(
    py: Python<'_>,
    operation: &str,
    input: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let a = input
        .map(values::input)
        .transpose()?
        .unwrap_or_else(|| json!({}));
    output(py, || match operation {
        "compute_merge" => encode(obs::compute::merge_link_indices(&field::<
            Vec<Vec<obs::compute::ComputeLink>>,
        >(&a, "groups")?)),
        "compute_scope" => encode(obs::compute::scope_plan(
            &field::<Vec<obs::compute::ComputeLink>>(&a, "links")?,
            a.get("recorder_id").and_then(Value::as_u64),
            a.get("epoch").and_then(Value::as_u64),
            string(&a, "role"),
            string(&a, "name"),
            a.get("shared").is_some_and(config::value_truthy),
        )),
        "analyze_summary" => encode(
            obs::analyze::summarize_report(
                a.get("report").unwrap_or(&Value::Null),
                optional(&a, "window").unwrap_or("cum"),
                a.get("top").and_then(Value::as_u64).unwrap_or(12) as usize,
                a.get("budget_ms").and_then(obs::float::number),
            )
            .map_err(PyValueError::new_err)?,
        ),
        "new_session" => encode(collector::new_session()),
        "profiler_plan" => encode(
            obs::profiler_coordinator::advance(string(&a, "stage"), field(&a, "context")?)
                .map_err(PyValueError::new_err)?,
        ),
        "process_identity" => encode(collector::process_identity()),
        "participant_summary" => encode(collector::participant_summary(&parse(a)?)),
        "merge_results" => encode(
            collector::merge_results(&parse(a)?)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        ),
        "collect_trace_summaries" => encode(collector::collect_trace_summaries(&parse(a)?)),
        "collect_request_traces" => encode(
            collector::collect_request_traces(&field(&a, "results")?, optional(&a, "trace_id"))
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        ),
        "request_trace_payload" => encode(
            collector::request_trace_payload(string(&a, "trace_id"), field(&a, "traces")?)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        ),
        "request_trace_report" => encode(
            collector::request_trace_report(&field::<Vec<Value>>(&a, "traces")?)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        ),
        "span_intervals" => {
            let span: Span = parse(a)?;
            encode(
                span.intervals()
                    .into_iter()
                    .map(|(from, to, dt)| (from, to, obs::float::value(dt)))
                    .collect::<Vec<_>>(),
            )
        }
        "span_metrics" => {
            let span: Span = parse(a)?;
            encode(
                span.metric_intervals()
                    .into_iter()
                    .map(|(name, dt)| (name, obs::float::value(dt)))
                    .collect::<Vec<_>>(),
            )
        }
        "span_total" => {
            let span: Span = parse(a)?;
            encode(span.total_dt().map(obs::float::value))
        }
        "span_cross" => {
            let span: Span = parse(a)?;
            encode(span.cross_role_dt().map(obs::float::value))
        }
        "snapshot_merge" => {
            let mut snap: StatSnapshot = field(&a, "left")?;
            snap.merge(&field(&a, "right")?);
            encode(snap)
        }
        "report_merge_role" => {
            let mut report: report::GlobalReport = field(&a, "report")?;
            report.merge_role(string(&a, "role"), field(&a, "snapshot")?);
            encode(report)
        }
        "report_dict" => {
            let report: report::GlobalReport = parse(a)?;
            encode(report.to_value())
        }
        "report_text" => {
            let report: report::GlobalReport = field(&a, "report")?;
            encode(report.render_text(&field::<Vec<String>>(&a, "windows")?))
        }
        "render_local" => encode(report::render_local(
            &field(&a, "snapshot")?,
            string(&a, "role"),
            &field::<Vec<String>>(&a, "windows")?,
        )),
        _ => Err(PyValueError::new_err(format!(
            "unknown timeline operation {operation}"
        ))),
    })
}
#[pyfunction]
#[pyo3(signature=(event_loop,port,registry,path,body,timeout_ms=5000,identify_targets=false,require_route=false))]
fn timeline_broadcast_async(
    py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
    registry:&NativeServiceRegistry,path:String,body:&Bound<'_,PyAny>,timeout_ms:u64,identify_targets:bool,require_route:bool,
)->PyResult<Py<PyAny>> {
    use crate::observability::http::Broadcast;
    let source=crate::observability::http::NativeBroadcast(registry.registry());let body=values::input(body)?;
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
        async move {
            let results=source.broadcast(path,body,Duration::from_millis(timeout_ms),identify_targets,require_route).await
                .map_err(|error|PyRuntimeError::new_err(error.to_string()))?;
            encode(results)
        },|value,py|values::output(py,&value),|error|error,||Ok(()))
}
pub(crate) use crate::observability::http::participant_result;

#[pyfunction]
fn timeline_attach_native_mm(
    py: Python<'_>,
    endpoint: &str,
    response: &Bound<'_, PyAny>,
    action: &str,
    body: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let response = values::input(response)?;
    let body = values::input(body)?;
    if !response.is_object() || !body.is_object() {
        return Err(PyValueError::new_err(
            "timeline response and body must be objects",
        ));
    }
    output(py, || {
        Ok(collector::attach_native_mm(
            endpoint, response, action, &body,
        ))
    })
}
#[pyfunction]
fn timeline_enabled() -> bool {
    config::is_enabled()
}
#[pyfunction]
fn timeline_request_trace_enabled() -> bool {
    config::request_trace_enabled()
}
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    statistics::register(module)?;
    events::register(module)?;
    module.add_function(wrap_pyfunction!(timeline_enabled, module)?)?;
    module.add_function(wrap_pyfunction!(timeline_request_trace_enabled, module)?)?;
    module.add_class::<NativeProcessProfiler>()?;
    module.add_class::<NativeProfilerControlSession>()?;
    module.add_class::<NativeRequestTraceRecorder>()?;
    module.add_class::<NativeWindowedStat>()?;
    module.add_class::<NativeTimelineRecorder>()?;
    module.add_class::<NativeTDigest>()?;
    module.add_class::<NativeRunningStat>()?;
    module.add_class::<NativeAggregator>()?;
    module.add_function(wrap_pyfunction!(timeline_config, module)?)?;
    module.add_function(wrap_pyfunction!(timeline_operation, module)?)?;
    module.add_function(wrap_pyfunction!(timeline_broadcast_async, module)?)?;
    module.add_function(wrap_pyfunction!(timeline_attach_native_mm, module)?)?;
    Ok(())
}
#[pyclass]
struct NativeProfilerControlSession {
    session: std::sync::Mutex<obs::profiler_coordinator::ProfilerControlSession>,
}
#[pymethods]
impl NativeProfilerControlSession {
    #[new]
    fn new(context: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            session: std::sync::Mutex::new(obs::profiler_coordinator::ProfilerControlSession::new(
                values::input(context)?,
            )),
        })
    }
    #[pyo3(signature=(callbacks=None,*,backend_session=None,external_running=false))]
    fn step(
        &self,
        py: Python<'_>,
        callbacks: Option<&Bound<'_, PyAny>>,
        backend_session: Option<&Bound<'_, PyAny>>,
        external_running: bool,
    ) -> PyResult<Py<PyAny>> {
        let callbacks = match callbacks {
            Some(value) if !value.is_none() => Some(values::input(value)?),
            _ => None,
        };
        let backend_session = match backend_session {
            Some(value) => Some(values::input(value)?),
            None => None,
        };
        let response = py
            .without_gil(|| {
                self.session
                    .lock()
                    .unwrap()
                    .step(callbacks, backend_session, external_running)
            })
            .map_err(PyValueError::new_err)?;
        values::output(py, &response)
    }
}
