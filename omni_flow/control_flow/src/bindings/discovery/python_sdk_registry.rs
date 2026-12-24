//! Native compatibility owner for explicitly injected Redis/business SDKs.
//! Production service registration still uses the native Redis connection pool.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::discovery::{
    balance::{LoadBalanceSpec, RouteAddress},
    codec::{self, ListElement, ListValueType},
    registry::RouteRequests,
    utils::{resolve_route_key, role_replicas_hash, RoleMeta, RoleRouteCandidate},
};
use crate::python_roles::PythonRequestKey;
use crate::roles::subscribers::PreloadSubscribers;
use indexmap::IndexMap;
use num_bigint::BigInt;
use pyo3::{
    exceptions::{PyException, PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyTuple},
};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    str::FromStr,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Condvar, Mutex,
    },
    thread::{self, JoinHandle},
    time::{Duration, SystemTime, UNIX_EPOCH},
};
fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}
fn error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}
fn encode(value: &Value) -> PyResult<String> {
    serde_json::to_string(value).map_err(error)
}
fn object(py: Python<'_>, value: &Value) -> PyResult<Py<PyAny>> {
    crate::python_payload::to_py(py, value)
}
/// Adapt the registry's declared Python DTOs without an intermediate wire text.
/// Real Redis records still use the explicit encode/parse helpers above.
pub(crate) fn value(py: Python<'_>, object: &Bound<'_, PyAny>) -> PyResult<Value> {
    fn adapt(
        py: Python<'_>,
        object: &Bound<'_, PyAny>,
        ancestors: &mut std::collections::HashSet<usize>,
    ) -> PyResult<Value> {
        if object.is_none()
            || object.is_instance_of::<PyBool>()
            || object.is_instance_of::<PyInt>()
            || object.is_instance_of::<PyFloat>()
            || object.is_instance_of::<pyo3::types::PyString>()
        {
            return crate::python_protocol::from_python(object);
        }
        if let Ok(request) = object.extract::<PyRef<'_, PythonRequestKey>>() {
            return serde_json::to_value(&request.request).map_err(error);
        }
        // Common local DTO containers cannot be one of the declared type
        // objects, so avoid importing builtins before their recursive branch.
        if !object.is_exact_instance_of::<PyDict>()
            && !object.is_exact_instance_of::<PyList>()
            && !object.is_exact_instance_of::<PyTuple>()
        {
            for name in ["str", "int", "float"] {
                if object.is(&py.import("builtins")?.getattr(name)?) {
                    return Ok(Value::String(name.into()));
                }
            }
        }
        let pointer = object.as_ptr() as usize;
        if !ancestors.insert(pointer) {
            return Err(pyo3::exceptions::PyRecursionError::new_err(
                "circular registry DTO reference",
            ));
        }
        let result = (|| {
            if let Ok(mapping) = object.downcast::<PyDict>() {
                let mut fields = serde_json::Map::new();
                // Recursive SDK attributes may mutate the dictionary. Python's
                // iterator raises RuntimeError instead of a PyDict.iter panic,
                // and also retains a dictionary subclass's items() override.
                for pair in mapping.call_method0("items")?.try_iter()? {
                    let pair = pair?;
                    let key = crate::python_protocol::local_mapping_key(&pair.get_item(0)?)?;
                    fields.insert(key, adapt(py, &pair.get_item(1)?, ancestors)?);
                }
                return Ok(Value::Object(fields));
            }
            if object.is_instance_of::<PyList>() || object.is_instance_of::<PyTuple>() {
                return object
                    .try_iter()?
                    .map(|item| adapt(py, &item?, ancestors))
                    .collect::<PyResult<Vec<_>>>()
                    .map(Value::Array);
            }
            // Native graph declarations retain opaque Python fields without
            // pretending to be dataclasses. Preserve the same registry schema
            // and recurse with this boundary's cycle/key handling.
            if let Some(values) = crate::python_graph_define::field_items(object)? {
                if !object.hasattr("__dataclass_fields__")? {
                    let mut fields = serde_json::Map::new();
                    for (name, value) in values {
                        fields.insert(name.into(), adapt(py, value.bind(py), ancestors)?);
                    }
                    if object.is_instance_of::<crate::python_graph_define::NativeLoadBalance>() {
                        let kind = object.get_type().name()?.to_str()?.trim_end_matches("LoadBalance").to_owned();
                        fields.insert("type".into(), Value::String(kind));
                    }
                    return Ok(Value::Object(fields));
                }
            }
            let dataclasses = py.import("dataclasses")?;
            if dataclasses
                .call_method1("is_dataclass", (object,))?
                .is_truthy()?
            {
                let mut fields = serde_json::Map::new();
                for field in dataclasses.call_method1("fields", (object,))?.try_iter()? {
                    let name: String = field?.getattr("name")?.extract()?;
                    fields.insert(
                        name.clone(),
                        adapt(py, &object.getattr(name.as_str())?, ancestors)?,
                    );
                }
                if object.is_instance_of::<crate::python_graph_define::NativeLoadBalance>() {
                    let kind = object
                        .get_type()
                        .name()?
                        .to_str()?
                        .trim_end_matches("LoadBalance")
                        .to_owned();
                    fields.insert("type".into(), Value::String(kind));
                }
                return Ok(Value::Object(fields));
            }
            Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "unsupported registry boundary object {}",
                object.get_type().name()?
            )))
        })();
        ancestors.remove(&pointer);
        result
    }
    adapt(py, object, &mut std::collections::HashSet::new())
}
fn invoke(
    py: Python<'_>,
    owner: &Bound<'_, PyAny>,
    method: &str,
    args: &[Value],
    kwargs: &Value,
) -> PyResult<Py<PyAny>> {
    let args = PyTuple::new(
        py,
        args.iter()
            .map(|arg| object(py, arg))
            .collect::<PyResult<Vec<_>>>()?,
    )?;
    let kwargs = object(py, kwargs)?;
    Ok(owner
        .call_method(method, args, Some(kwargs.bind(py).downcast::<PyDict>()?))?
        .unbind())
}
fn ordinary(py: Python<'_>, failure: PyErr, fallback: Value) -> PyResult<Value> {
    if failure.is_instance_of::<PyException>(py) {
        Ok(fallback)
    } else {
        Err(failure)
    }
}
fn s<'a>(args: &'a Value, key: &str) -> &'a str {
    args[key].as_str().unwrap_or_default()
}
fn keys(args: &Value) -> Vec<Value> {
    args["keys"].as_array().cloned().unwrap_or_default()
}
fn fields(values: &[Value], results: &[Value]) -> Value {
    Value::Object(
        values
            .iter()
            .zip(results)
            .filter_map(|(key, value)| key.as_str().map(|key| (key.to_owned(), value.clone())))
            .collect(),
    )
}
fn n(args: &Value, key: &str, fallback: i64) -> i64 {
    args[key].as_i64().unwrap_or(fallback)
}
fn key(prefix: &str, session: &str, gc: &str) -> String {
    format!("omni:{prefix}:{session}:{gc}")
}
pub(crate) fn typed_element(py: Python<'_>, raw: &Bound<'_, PyAny>) -> PyResult<ListElement> {
    if raw.is_instance_of::<PyBool>() {
        return Ok(ListElement::Bool(raw.extract()?));
    }
    if raw.is_instance_of::<PyInt>() {
        return Ok(ListElement::Integer(
            BigInt::from_str(raw.str()?.to_str()?).map_err(error)?,
        ));
    }
    if raw.is_instance_of::<PyFloat>() {
        return Ok(ListElement::Float(raw.extract()?));
    }
    let _ = py;
    Ok(ListElement::String(raw.str()?.to_str()?.into()))
}
pub(crate) fn element_to_python(py: Python<'_>, value: ListElement) -> PyResult<Py<PyAny>> {
    match value {
        ListElement::Integer(value) => Ok(py
            .import("builtins")?
            .getattr("int")?
            .call1((value.to_string(),))?
            .unbind()),
        ListElement::Float(value) => Ok(value.into_pyobject(py)?.unbind().into_any()),
        ListElement::String(value) => Ok(value.into_pyobject(py)?.unbind().into_any()),
        ListElement::Bool(value) => Ok(value.into_pyobject(py)?.to_owned().unbind().into_any()),
    }
}
pub(crate) fn elements_to_python(
    py: Python<'_>,
    values: Option<Vec<ListElement>>,
) -> PyResult<Py<PyAny>> {
    match values {
        None => Ok(py.None()),
        Some(values) => Ok(PyList::new(
            py,
            values
                .into_iter()
                .map(|value| element_to_python(py, value))
                .collect::<PyResult<Vec<_>>>()?,
        )?
        .unbind()
        .into_any()),
    }
}
#[pyfunction]
pub fn sdk_encode_element(py: Python<'_>, raw: &Bound<'_, PyAny>) -> PyResult<String> {
    codec::encode_element(&typed_element(py, raw)?).map_err(error)
}
#[pyfunction]
pub fn sdk_decode_element(py: Python<'_>, raw: &str, kind: &str) -> PyResult<Py<PyAny>> {
    let kind = match kind {
        "int" => ListValueType::Integer,
        "float" => ListValueType::Float,
        _ => ListValueType::String,
    };
    match codec::decode_element(raw, kind).map_err(error)? {
        ListElement::Integer(value) => Ok(py
            .import("builtins")?
            .getattr("int")?
            .call1((value.to_string(),))?
            .unbind()),
        ListElement::Float(value) => Ok(value.into_pyobject(py)?.unbind().into_any()),
        ListElement::String(value) => Ok(value.into_pyobject(py)?.unbind().into_any()),
        ListElement::Bool(value) => Ok(value.into_pyobject(py)?.to_owned().unbind().into_any()),
    }
}

/// Route traversal is native; only Python's object-to-string operation crosses
/// the SDK boundary. JSON cannot retain tuple/list identity or custom __str__.
#[pyfunction]
pub(crate) fn sdk_resolve_route_key(
    route_key: &str,
    request_meta: &Bound<'_, PyAny>,
    session_id: &Bound<'_, PyAny>,
) -> PyResult<String> {
    let fallback = || session_id.str()?.to_str().map(str::to_owned);
    let mut parts = route_key.split('.').peekable();
    if parts.peek() == Some(&"req") {
        parts.next();
    }
    if request_meta.is_none() || parts.peek().is_none() {
        return fallback();
    }
    let mut current = request_meta.clone();
    for part in parts {
        let Ok(mapping) = current.downcast::<PyDict>() else {
            return fallback();
        };
        let Some(next) = mapping.get_item(part)? else {
            return fallback();
        };
        current = next;
    }
    if current.is_none() {
        fallback()
    } else {
        current.str()?.to_str().map(str::to_owned)
    }
}

/// Keep native affinity inputs separate from JSON transport arguments. Native
/// code selects the declared keys and follows their paths before rendering the
/// one selected Python object, so metadata is never retyped by a JSON roundtrip.
pub(crate) fn route_object_arguments(
    py: Python<'_>,
    args: &Bound<'_, PyDict>,
) -> PyResult<(Value, HashMap<String, String>)> {
    let copied = args.copy()?;
    let original = args
        .get_item("request_meta")?
        .unwrap_or_else(|| py.None().into_bound(py));
    if copied.contains("request_meta")? {
        copied.del_item("request_meta")?;
    }
    let session = args
        .get_item("session_id")?
        .unwrap_or_else(|| py.None().into_bound(py));
    let mut session_text = session.str()?.to_str()?.to_owned();
    copied.set_item("session_id", &session_text)?;
    let mut metadata = original;
    if let Some(request) = args
        .get_item("request_key")?
        .filter(|request| !request.is_none())
    {
        let key = request
            .extract::<PyRef<'_, PythonRequestKey>>()?
            .request
            .clone();
        if session.is_truthy()? && session_text != key.session_id() {
            return Err(error("session_id does not match request_key"));
        }
        session_text = key.session_id().to_owned();
        copied.set_item("session_id", &session_text)?;
        let dict = py.import("builtins")?.getattr("dict")?;
        metadata = if metadata.is_truthy()? {
            dict.call1((metadata,))?
        } else {
            dict.call0()?
        };
        metadata.call_method1("setdefault", ("session_id", key.session_id()))?;
        metadata.call_method1("setdefault", ("gc_id", key.gc_id()))?;
    }
    let raw = value(py, copied.as_any())?;
    let requests: RouteRequests =
        serde_json::from_value(raw["role_interface_strategy_and_count_map"].clone())
            .map_err(error)?;
    let fallback = session_text.into_pyobject(py)?.into_any();
    let mut strings = HashMap::new();
    for (_, interfaces) in requests {
        for (_, (spec, _)) in interfaces {
            if let Some(key) = spec.input_key_name() {
                let inputs = if metadata.is_none() { py.None().into_bound(py) }
                    else { metadata.call_method1("get", ("inputs", py.None()))? };
                if !inputs.is_none() {
                    let scalar = inputs.call_method1("get", (key, py.None()))?;
                    if !scalar.is_none() {
                        let scalar = if scalar.is_instance_of::<pyo3::types::PyBool>() {
                            return Err(error(format!("routing input {key:?} must be int or string")));
                        } else if scalar.is_instance_of::<pyo3::types::PyInt>() {
                            serde_json::from_str::<Value>(scalar.str()?.to_str()?).map_err(error)?
                        } else if scalar.is_instance_of::<pyo3::types::PyString>() {
                            Value::String(scalar.extract()?)
                        } else {
                            return Err(error(format!("routing input {key:?} must be int or string")));
                        };
                        let input = serde_json::json!({key: scalar});
                        strings.insert(crate::discovery::utils::input_affinity_slot(key),
                            crate::discovery::utils::input_affinity_key(key, Some(&input)).map_err(error)?);
                    }
                }
            } else if let Some(key) = spec.route_key() {
                if !strings.contains_key(key) {
                    strings.insert(
                        key.to_owned(),
                        sdk_resolve_route_key(key, &metadata, &fallback)?,
                    );
                }
            }
        }
    }
    Ok((raw, strings))
}
#[pyfunction]
#[pyo3(signature=(strategy,roles,role="",interface="",redis=None))]
fn sdk_make_strategy(
    py: Python<'_>,
    strategy: &Bound<'_, PyAny>,
    roles: &Bound<'_, PyAny>,
    role: &str,
    interface: &str,
    redis: Option<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    let redis = redis.ok_or_else(|| {
        error("All LB strategies require a Redis client; pass redis_client to _make_strategy")
    })?;
    let define = py.import("omni_flow.control_flow.sdk.graph")?;
    if !strategy.is_instance(&define.getattr("LoadBalance")?)? {
        return Err(error(format!(
            "Unknown load balance strategy: {}",
            strategy.repr()?
        )));
    }
    let keyed = strategy.is_instance(&define.getattr("KeyedLoadBalance")?)?;
    let name = if strategy.is_instance(&define.getattr("BroadcastLoadBalance")?)? {
        "BroadcastLoadBalanceStrategy"
    } else if keyed {
        "KeyedLoadBalanceStrategy"
    } else {
        "RoundRobinLoadBalanceStrategy"
    };
    let factory = py
        .import("omni_flow.control_flow.tests.discovery_diagnostics.load_balance_strategy")?
        .getattr(name)?;
    if keyed {
        let kwargs = PyDict::new(py);
        kwargs.set_item("redis_client", redis)?;
        kwargs.set_item("role_name", role)?;
        kwargs.set_item("interface", interface)?;
        Ok(factory.call((roles,), Some(&kwargs))?.unbind())
    } else {
        Ok(factory.call1((roles, redis))?.unbind())
    }
}
#[derive(Clone, PartialEq, Eq, Hash)]
struct StrategyKey {
    role: String,
    interface: String,
    spec: LoadBalanceSpec,
}
struct StrategyEntry {
    state: Mutex<StrategyState>,
    ready: Condvar,
    // Serialize topology changes without holding the snapshot state during SDK callbacks.
    update_gate: Mutex<()>,
}
#[derive(Default)]
struct StrategyState {
    ready: Option<StrategyReady>,
    failure: Option<PyErr>,
}
struct StrategyReady {
    strategy: Arc<Py<PyAny>>,
    topology: String,
}
struct SdkThread {
    stop: Mutex<bool>,
    wake: Condvar,
    alive: AtomicBool,
    worker: Mutex<Option<JoinHandle<()>>>,
}
impl SdkThread {
    fn spawn(owner: Py<PyAny>, method: &'static str, interval: f64) -> PyResult<Arc<Self>> {
        let interval = crate::support::deadline::duration_from_seconds(if interval.is_nan() {
            interval
        } else {
            interval.max(0.0)
        })
        .map_err(error)?;
        let state = Arc::new(Self {
            stop: Mutex::new(false),
            wake: Condvar::new(),
            alive: AtomicBool::new(true),
            worker: Mutex::new(None),
        });
        let active = state.clone();
        let worker = thread::Builder::new()
            .name(format!("redis-sdk-{method}"))
            .spawn(move || {
                while !*active.stop.lock().unwrap() {
                    let alive = omni_native_runtime::bindings::python::with_python(|py| -> PyResult<bool> {
                        let owner = owner.call0(py)?;
                        if owner.bind(py).is_none() {
                            return Ok(false);
                        }
                        match owner.call_method0(py, method) {
                            Ok(_) => Ok(true),
                            Err(failure) if failure.is_instance_of::<PyException>(py) => Ok(true),
                            Err(_) => Ok(false),
                        }
                    })
                    .unwrap_or(false);
                    if !alive {
                        break;
                    }
                    let deadline = crate::support::deadline::after(interval);
                    let mut stop = active.stop.lock().unwrap();
                    while !*stop {
                        let remaining = deadline
                            .map(|at| at.saturating_duration_since(std::time::Instant::now()))
                            .unwrap_or(Duration::MAX);
                        if remaining.is_zero() {
                            break;
                        }
                        stop = active
                            .wake
                            .wait_timeout_while(
                                stop,
                                crate::support::deadline::wait_slice(remaining),
                                |stop| !*stop,
                            )
                            .unwrap()
                            .0;
                    }
                }
                // join_timeout checks alive under stop before entering wait.
                // Use that same mutex so completion cannot notify in the gap.
                let _completion = active.stop.lock().unwrap();
                active.alive.store(false, Ordering::Release);
                active.wake.notify_all();
            })
            .map_err(error)?;
        *state.worker.lock().unwrap() = Some(worker);
        Ok(state)
    }
    fn stop(&self) {
        *self.stop.lock().unwrap() = true;
        self.wake.notify_all();
    }
    fn join(&self) {
        if let Some(worker) = self.worker.lock().unwrap().take() {
            if worker.thread().id() != thread::current().id() {
                let _ = worker.join();
            }
        }
    }
    fn join_timeout(&self, timeout: Option<f64>) -> crate::Result<()> {
        if let Some(timeout) = timeout {
            let duration = crate::support::deadline::duration_from_seconds(if timeout.is_nan() {
                timeout
            } else {
                timeout.max(0.0)
            })?;
            let deadline = crate::support::deadline::after(duration);
            let mut stop = self.stop.lock().unwrap();
            while self.alive.load(Ordering::Acquire) {
                let remaining = deadline
                    .map(|at| at.saturating_duration_since(std::time::Instant::now()))
                    .unwrap_or(Duration::MAX);
                if remaining.is_zero() {
                    break;
                }
                stop = self
                    .wake
                    .wait_timeout_while(
                        stop,
                        crate::support::deadline::wait_slice(remaining),
                        |_| self.alive.load(Ordering::Acquire),
                    )
                    .unwrap()
                    .0;
            }
            if self.alive.load(Ordering::Acquire) {
                return Ok(());
            }
        }
        self.join();
        Ok(())
    }
}
#[pyclass(
    name = "RedisSDKThread",
    module = "omni_flow.control_flow._native"
)]
pub struct PythonSdkThread {
    inner: Arc<SdkThread>,
}
#[pymethods]
impl PythonSdkThread {
    fn is_alive(&self) -> bool {
        self.inner.alive.load(Ordering::Acquire)
    }
    #[pyo3(signature=(timeout=None))]
    fn join(&self, py: Python<'_>, timeout: Option<f64>) -> PyResult<()> {
        py.without_gil(|| self.inner.join_timeout(timeout))
            .map_err(error)
    }
}
#[derive(Default)]
struct Lifecycle {
    running: bool,
    heartbeat: Option<Arc<SdkThread>>,
    query: Option<Arc<SdkThread>>,
}
#[pyclass(
    name = "RedisSDKRegistry",
    module = "omni_flow.control_flow._native"
)]
pub struct PythonSdkRegistry {
    owner: Py<PyAny>,
    config: Value,
    cache: Mutex<Value>,
    strategies: Mutex<HashMap<StrategyKey, Arc<StrategyEntry>>>,
    gate: PreloadSubscribers,
    heartbeat: Mutex<Option<f64>>,
    lifecycle: Mutex<Lifecycle>,
}
impl PythonSdkRegistry {
    fn owner<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let owner = self.owner.call0(py)?;
        if owner.bind(py).is_none() {
            Err(PyRuntimeError::new_err(
                "Redis SDK registry owner has been released",
            ))
        } else {
            Ok(owner.into_bound(py))
        }
    }
    fn redis<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.owner(py)?.getattr("_redis")
    }
    fn sdk(&self, method: &str, args: Vec<Value>, kwargs: Value) -> PyResult<Value> {
        omni_native_runtime::bindings::python::with_python(|py| {
            value(
                py,
                invoke(py, &self.redis(py)?, method, &args, &kwargs)?.bind(py),
            )
        })
    }
    fn write(&self, method: &str, args: Vec<Value>, kwargs: Value) -> PyResult<()> {
        omni_native_runtime::bindings::python::with_python(|py| {
            invoke(py, &self.redis(py)?, method, &args, &kwargs)?;
            Ok(())
        })
    }
    fn pipeline(
        &self,
        commands: Vec<(&str, Vec<Value>, Value)>,
        transaction: bool,
        read: bool,
    ) -> PyResult<Value> {
        omni_native_runtime::bindings::python::with_python(|py| {
            let pipeline = invoke(
                py,
                &self.redis(py)?,
                "pipeline",
                &[],
                &json!({"transaction":transaction}),
            )?;
            for (method, args, kwargs) in commands {
                invoke(py, pipeline.bind(py), method, &args, &kwargs)?;
            }
            let result = pipeline.call_method0(py, "execute")?;
            if read {
                value(py, result.bind(py))
            } else {
                Ok(Value::Null)
            }
        })
    }
    fn owner_call(&self, method: &str, args: Vec<Value>, kwargs: Value) -> PyResult<Value> {
        omni_native_runtime::bindings::python::with_python(|py| {
            value(
                py,
                invoke(py, &self.owner(py)?, method, &args, &kwargs)?.bind(py),
            )
        })
    }
    fn scan(&self, pattern: &str, count: i64) -> PyResult<Vec<Value>> {
        let mut cursor = 0;
        let mut matched = vec![];
        loop {
            let reply = self.sdk(
                "scan",
                vec![json!(cursor)],
                json!({"match":pattern,"count":count}),
            )?;
            cursor = reply[0]
                .as_i64()
                .ok_or_else(|| error("invalid Redis SCAN cursor"))?;
            matched.extend(
                reply[1]
                    .as_array()
                    .ok_or_else(|| error("invalid Redis SCAN keys"))?
                    .clone(),
            );
            if cursor == 0 {
                return Ok(matched);
            }
        }
    }
    fn members(&self, key: &str) -> PyResult<Vec<Value>> {
        omni_native_runtime::bindings::python::with_python(|py| {
            let raw = invoke(py, &self.redis(py)?, "smembers", &[json!(key)], &json!({}))?;
            raw.bind(py)
                .try_iter()?
                .map(|item| value(py, &item?))
                .collect()
        })
    }
    fn load_role(&self, role: &str, filter: bool) -> PyResult<Value> {
        let index = format!("omni:role_index:{role}");
        let names = self.members(&index)?;
        let data = if names.len() > 1 {
            self.pipeline(
                names
                    .iter()
                    .map(|name| ("hgetall", vec![name.clone()], json!({})))
                    .collect(),
                false,
                true,
            )?
        } else {
            json!(names
                .iter()
                .map(|name| self.sdk("hgetall", vec![name.clone()], json!({})))
                .collect::<PyResult<Vec<_>>>()?)
        };
        let timeout = self.settings_value()["healthy_timeout"].as_f64().unwrap();
        let mut stale = vec![];
        let mut output = IndexMap::new();
        for (name, raw) in names.into_iter().zip(data.as_array().into_iter().flatten()) {
            let Some(raw) = raw.as_object().filter(|raw| !raw.is_empty()) else {
                stale.push(name);
                continue;
            };
            let hash = raw
                .iter()
                .map(|(key, val)| {
                    (
                        key.clone(),
                        val.as_str()
                            .map(str::to_owned)
                            .unwrap_or_else(|| val.to_string()),
                    )
                })
                .collect();
            let meta = RoleMeta::from_hash(&hash, role).map_err(error)?;
            if filter && !meta.is_healthy(now(), timeout) {
                stale.push(name);
            } else {
                output.insert(meta.instance_id.clone(), meta);
            }
        }
        if !stale.is_empty() {
            let mut args = vec![json!(index)];
            args.extend(stale);
            self.write("srem", args, json!({}))?;
        }
        Ok(json!(output))
    }
    fn load_all(&self, filter: bool) -> PyResult<Value> {
        let mut roles = serde_json::Map::new();
        for name in self.scan("omni:role_index:*", 200)? {
            let role = name
                .as_str()
                .unwrap_or_default()
                .strip_prefix("omni:role_index:")
                .unwrap_or_default();
            let replicas = self.owner_call(
                "_load_role_from_redis",
                vec![json!(role)],
                json!({"filter_unhealthy":filter}),
            )?;
            if replicas
                .as_object()
                .is_some_and(|replicas| !replicas.is_empty())
            {
                roles.insert(role.into(), replicas);
            }
        }
        Ok(Value::Object(roles))
    }
    fn strategy(
        &self,
        key: &StrategyKey,
        spec: &Value,
        roles: &Value,
        topology: &str,
    ) -> PyResult<Py<PyAny>> {
        let (entry, creator) = {
            let mut entries = self.strategies.lock().unwrap();
            if let Some(entry) = entries.get(key) {
                (entry.clone(), false)
            } else {
                let entry = Arc::new(StrategyEntry {
                    state: Mutex::new(StrategyState::default()),
                    ready: Condvar::new(),
                    update_gate: Mutex::new(()),
                });
                entries.insert(key.clone(), entry.clone());
                (entry, true)
            }
        };
        if creator {
            let result = omni_native_runtime::bindings::python::with_python(|py| -> PyResult<Py<PyAny>> {
                let owner = self.owner(py)?;
                let definition = py
                    .import("omni_flow.control_flow.tests.discovery_diagnostics.register")?
                    .getattr("_strategy_from_dict")?
                    .call1((object(py, spec)?,))?;
                let replicas = py
                    .import("omni_flow.control_flow.tests.discovery_diagnostics.register")?
                    .getattr("_role_inventory_from_values")?
                    .call1((object(py, roles)?,))?;
                let kwargs = PyDict::new(py);
                kwargs.set_item("role_name", &key.role)?;
                kwargs.set_item("interface", &key.interface)?;
                kwargs.set_item("redis_client", owner.getattr("_redis")?)?;
                Ok(owner
                    .call_method("_make_strategy", (definition, replicas), Some(&kwargs))?
                    .unbind())
            });
            match result {
                Ok(strategy) => {
                    let returned = omni_native_runtime::bindings::python::with_python(|py| strategy.clone_ref(py));
                    entry.state.lock().unwrap().ready = Some(StrategyReady {
                        strategy: Arc::new(strategy),
                        topology: topology.into(),
                    });
                    entry.ready.notify_all();
                    return Ok(returned);
                }
                Err(failure) => {
                    entry.state.lock().unwrap().failure =
                        Some(omni_native_runtime::bindings::python::with_python(|py| failure.clone_ref(py)));
                    self.strategies.lock().unwrap().remove(key);
                    entry.ready.notify_all();
                    return Err(failure);
                }
            }
        }
        let mut state = entry.state.lock().unwrap();
        while state.ready.is_none() {
            if let Some(failure) = &state.failure {
                return Err(omni_native_runtime::bindings::python::with_python(|py| failure.clone_ref(py)));
            }
            state = entry.ready.wait(state).unwrap();
        }
        if state.ready.as_ref().unwrap().topology == topology {
            return Ok(omni_native_runtime::bindings::python::with_python(|py| {
                state.ready.as_ref().unwrap().strategy.clone_ref(py)
            }));
        }
        drop(state);
        let _update = entry.update_gate.lock().unwrap();
        let (strategy, needs_update) = {
            let state = entry.state.lock().unwrap();
            let ready = state.ready.as_ref().unwrap();
            (
                omni_native_runtime::bindings::python::with_python(|py| ready.strategy.clone_ref(py)),
                ready.topology != topology,
            )
        };
        if needs_update {
            // Injected update_role callbacks can read the published strategy view.
            // Publish the new topology only after the real callback succeeds.
            omni_native_runtime::bindings::python::with_python(|py| {
                let replicas = py
                    .import("omni_flow.control_flow.tests.discovery_diagnostics.register")?
                    .getattr("_role_inventory_from_values")?
                    .call1((object(py, roles)?,))?;
                strategy.call_method1(py, "update_role", (replicas,))?;
                Ok::<_, PyErr>(())
            })?;
            entry.state.lock().unwrap().ready.as_mut().unwrap().topology = topology.into();
        }
        Ok(strategy)
    }
    fn route(&self, args: &Value, structured: bool) -> PyResult<Value> {
        self.route_with_values(args, structured, None)
    }
    fn route_with_values(
        &self,
        args: &Value,
        structured: bool,
        values: Option<&HashMap<String, String>>,
    ) -> PyResult<Value> {
        let mut session = s(args, "session_id").to_owned();
        let mut metadata = args["request_meta"]
            .as_object()
            .cloned()
            .unwrap_or_default();
        if let Some(request) = args.get("request_key").filter(|value| !value.is_null()) {
            let request: crate::protocol::RequestKey =
                serde_json::from_value(request.clone()).map_err(error)?;
            if !session.is_empty() && session != request.session_id() {
                return Err(error("session_id does not match request_key"));
            }
            session = request.session_id().into();
            metadata
                .entry("session_id")
                .or_insert_with(|| json!(request.session_id()));
            metadata
                .entry("gc_id")
                .or_insert_with(|| json!(request.gc_id()));
        }
        let requests: RouteRequests =
            serde_json::from_value(args["role_interface_strategy_and_count_map"].clone())
                .map_err(error)?;
        let shared = args["session_role_level_only"].as_bool().unwrap_or(true);
        let fresh = structured && args["fresh"].as_bool().unwrap_or(true);
        let mut output = serde_json::Map::new();
        for (role, interfaces) in requests {
            let raw = self.owner_call(
                if fresh {
                    "_load_role_from_redis"
                } else {
                    "get_roles_by_name"
                },
                vec![json!(role)],
                json!({}),
            )?;
            let mut replicas: IndexMap<String, RoleMeta> =
                serde_json::from_value(raw).map_err(error)?;
            replicas.retain(|_, meta| meta.dp_size > 0);
            if replicas.is_empty() {
                continue;
            }
            let topology = role_replicas_hash(&replicas);
            let roles = json!(replicas);
            let mut jobs = vec![];
            for (interface, (spec, count)) in interfaces {
                let key = StrategyKey {
                    role: role.clone(),
                    interface: if shared && spec.is_keyed() {
                        String::new()
                    } else {
                        interface.clone()
                    },
                    spec: spec.clone(),
                };
                let route = spec
                    .route_key()
                    .map(|route| {
                        values
                            .and_then(|values| values.get(route))
                            .cloned()
                            .unwrap_or_else(|| {
                                resolve_route_key(
                                    route,
                                    Some(&Value::Object(metadata.clone())),
                                    &session,
                                )
                            })
                    })
                    .unwrap_or_else(|| session.clone());
                let raw = serde_json::to_value(&spec).map_err(error)?;
                let strategy = self.strategy(&key, &raw, &roles, &topology)?;
                jobs.push((interface, key, route, count, strategy));
            }
            let mut results = HashMap::<(StrategyKey, String, i64), Value>::new();
            let mut routes = serde_json::Map::new();
            for (interface, key, route, count, strategy) in jobs {
                let cache = (key.clone(), route.clone(), count);
                let raw = if key.spec.is_keyed() {
                    results.get(&cache).cloned()
                } else {
                    None
                };
                let selected = match raw {
                    Some(raw) => raw,
                    None => {
                        let raw = omni_native_runtime::bindings::python::with_python(|py| {
                            value(
                                py,
                                strategy
                                    .call_method1(py, "balance", (&route, count))?
                                    .bind(py),
                            )
                        })?;
                        let raw = if raw.is_null() { json!([]) } else { raw };
                        if key.spec.is_keyed() {
                            results.insert(cache, raw.clone());
                        }
                        raw
                    }
                };
                if structured {
                    let addresses: Vec<RouteAddress> =
                        serde_json::from_value(selected).map_err(error)?;
                    let mut candidates = vec![];
                    for (ip, port, dp_idx, ipc_path) in addresses {
                        let meta = replicas
                            .values()
                            .rev()
                            .find(|meta| meta.ip == ip && meta.port == port)
                            .ok_or_else(|| {
                                PyRuntimeError::new_err(format!(
                                    "load balancer selected unknown replica {role}@{ip}:{port}"
                                ))
                            })?;
                        candidates.push(RoleRouteCandidate {
                            role: role.clone(),
                            instance_id: meta.instance_id.clone(),
                            boot_id: meta.boot_id.clone(),
                            ip,
                            port,
                            dp_idx,
                            ipc_path,
                        });
                    }
                    routes.insert(interface, json!(candidates));
                } else {
                    routes.insert(interface, selected);
                }
            }
            output.insert(role, Value::Object(routes));
        }
        Ok(Value::Object(output))
    }
    fn settings_value(&self) -> Value {
        let interval = self.config["heartbeat_interval"].as_f64().unwrap_or(0.02);
        let ttl = ((interval * 8.0) as i64).max(
            std::env::var("OMNI_ROLE_KEY_TTL_FLOOR")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(8)
                .max(2),
        );
        let timeout = (interval * 4.0)
            .max(ttl as f64 / 2.0)
            .max(
                std::env::var("OMNI_ROLE_HEALTHY_TIMEOUT_FLOOR")
                    .ok()
                    .and_then(|value| value.parse().ok())
                    .unwrap_or(0.5),
            )
            .max(0.5);
        json!({"role_key_ttl":ttl,"healthy_timeout":timeout})
    }
    fn execute(&self, method: &str, args: &Value) -> PyResult<Value> {
        match method {
            "_heartbeat" | "heartbeat" => {
                let timestamp = now();
                let role = s(&self.config, "role_name");
                let ip = s(&self.config, "ip");
                let port = n(&self.config, "port", 0);
                let ttl = self.settings_value()["role_key_ttl"].as_i64().unwrap();
                let outcome = omni_native_runtime::bindings::python::with_python(|py| -> PyResult<()> {
                    let callback = self.owner(py)?.getattr("_script_heartbeat_hb")?;
                    let kwargs = PyDict::new(py);
                    kwargs.set_item(
                        "keys",
                        object(
                            py,
                            &json!([
                                format!("omni:role:{role}:{ip}:{port}"),
                                format!("omni:role_index:{role}"),
                                format!("omni:mm_map:{ip}:{port}"),
                                format!("omni:role_all_index:{role}")
                            ]),
                        )?,
                    )?;
                    let mm = self.config["memory_manager_port"]
                        .as_i64()
                        .filter(|port| *port != 0)
                        .map(|port| port.to_string())
                        .unwrap_or_default();
                    kwargs.set_item(
                        "args",
                        object(
                            py,
                            &json!([
                                ip,
                                port.to_string(),
                                timestamp.to_string(),
                                role,
                                format!("{ip}:{port}"),
                                n(&self.config, "dp_size", 1).to_string(),
                                n(&self.config, "node_world_size", 1).to_string(),
                                n(&self.config, "node_rank", 0).to_string(),
                                "healthy",
                                s(&self.config, "ipc_path"),
                                ttl.to_string(),
                                (ttl * 2).to_string(),
                                mm,
                                s(&self.config, "memory_manager_ipc_path"),
                                (365 * 24 * 3600).to_string(),
                                if self.config["register_all_index"].as_bool().unwrap_or(false) {
                                    "1"
                                } else {
                                    "0"
                                },
                                s(&self.config, "boot_id")
                            ]),
                        )?,
                    )?;
                    callback.call((), Some(&kwargs))?;
                    Ok(())
                });
                match outcome {
                    Ok(()) => {
                        *self.heartbeat.lock().unwrap() = Some(timestamp);
                        Ok(Value::Null)
                    }
                    Err(failure) => omni_native_runtime::bindings::python::with_python(|py| ordinary(py, failure, Value::Null)),
                }
            }
            "current_role_meta" => Ok(
                json!({"name":self.config["role_name"],"ip":self.config["ip"],"port":self.config["port"],"instance_id":format!("{}:{}",s(&self.config,"ip"),n(&self.config,"port",0)),"dp_size":self.config["dp_size"],"node_world_size":n(&self.config,"node_world_size",1),"node_rank":n(&self.config,"node_rank",0),"status":"healthy","ipc_path":self.config["ipc_path"],"heartbeat_ts":*self.heartbeat.lock().unwrap(),"boot_id":s(&self.config,"boot_id")}),
            ),
            "register_cancel_graph_call" => {
                let session = s(args, "session_id");
                let gc = s(args, "gc_id");
                let graph = key("cancel_gc", session, gc);
                let sessions = format!("omni:cancel_session:{session}");
                let raw = encode(&json!({"session_id":session,"gc_id":gc}))?;
                let ttl = n(args, "ttl", 86400).max(1);
                self.pipeline(
                    vec![
                        (
                            "delete",
                            vec![json!(key("cancel_mark", session, gc))],
                            json!({}),
                        ),
                        (
                            "hset",
                            vec![json!(graph), json!("__graph__"), json!(raw)],
                            json!({}),
                        ),
                        ("expire", vec![json!(graph), json!(ttl)], json!({})),
                        ("sadd", vec![json!(sessions), json!(gc)], json!({})),
                        ("expire", vec![json!(sessions), json!(ttl)], json!({})),
                    ],
                    true,
                    false,
                )
            }
            "get_cancel_graph_calls" => {
                let session = s(args, "session_id");
                let index = format!("omni:cancel_session:{session}");
                let names = if let Some(gc) = args["gc_id"].as_str() {
                    vec![json!(gc)]
                } else {
                    let mut names = self.members(&index)?;
                    names.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
                    names
                };
                if names.is_empty() {
                    return Ok(json!([]));
                }
                let results = self.pipeline(
                    names
                        .iter()
                        .map(|gc| {
                            (
                                "hexists",
                                vec![
                                    json!(key(
                                        "cancel_gc",
                                        session,
                                        gc.as_str().unwrap_or_default()
                                    )),
                                    json!("__graph__"),
                                ],
                                json!({}),
                            )
                        })
                        .collect(),
                    false,
                    true,
                )?;
                let mut active = vec![];
                let mut stale = vec![];
                for (gc, exists) in names
                    .into_iter()
                    .zip(results.as_array().into_iter().flatten())
                {
                    if exists
                        .as_bool()
                        .unwrap_or_else(|| exists.as_i64().unwrap_or_default() != 0)
                    {
                        active.push(gc);
                    } else {
                        stale.push(gc);
                    }
                }
                if !stale.is_empty() {
                    let mut args = vec![json!(index)];
                    args.extend(stale);
                    self.write("srem", args, json!({}))?;
                }
                Ok(json!(active))
            }
            "register_cancel_interface" => {
                let session = s(args, "session_id");
                let gc = s(args, "gc_id");
                let graph = key("cancel_gc", session, gc);
                let ip = s(&self.config, "ip");
                let port = n(&self.config, "port", 0);
                let interface = s(args, "interface");
                let field = format!("{ip}:{port}|{interface}");
                let endpoint = encode(
                    &json!({"session_id":session,"gc_id":gc,"role":self.config["role_name"],"ip":ip,"port":port,"ipc_path":self.config["ipc_path"],"interface":interface,"route_path":args["route_path"]}),
                )?;
                let results = self.pipeline(
                    vec![
                        (
                            "hset",
                            vec![json!(graph), json!(field), json!(endpoint)],
                            json!({}),
                        ),
                        (
                            "expire",
                            vec![json!(graph), json!(n(args, "ttl", 86400).max(1))],
                            json!({}),
                        ),
                        (
                            "get",
                            vec![json!(key("cancel_mark", session, gc))],
                            json!({}),
                        ),
                    ],
                    true,
                    true,
                )?;
                let result = results
                    .as_array()
                    .and_then(|results| results.last())
                    .unwrap_or(&Value::Null);
                Ok(json!(
                    !result.is_null()
                        && result != &Value::Bool(false)
                        && result != &json!(0)
                        && result != &json!("")
                ))
            }
            "mark_cancelled_graph_call" | "mark_cancelled_graph_calls" => {
                let names = if method == "mark_cancelled_graph_call" {
                    vec![args["gc_id"].clone()]
                } else {
                    args["gc_ids"].as_array().cloned().unwrap_or_default()
                };
                if names.is_empty() {
                    return Ok(Value::Null);
                }
                self.pipeline(
                    names
                        .iter()
                        .map(|gc| {
                            (
                                "set",
                                vec![
                                    json!(key(
                                        "cancel_mark",
                                        s(args, "session_id"),
                                        gc.as_str().unwrap_or_default()
                                    )),
                                    json!("1"),
                                ],
                                json!({"ex":n(args,"ttl",300).max(1)}),
                            )
                        })
                        .collect(),
                    true,
                    false,
                )
            }
            "is_cancelled_graph_call" => {
                let result = self.sdk(
                    "get",
                    vec![json!(key(
                        "cancel_mark",
                        s(args, "session_id"),
                        s(args, "gc_id")
                    ))],
                    json!({}),
                )?;
                Ok(json!(
                    !result.is_null()
                        && result != json!(false)
                        && result != json!(0)
                        && result != json!("")
                ))
            }
            "get_cancel_interfaces" => {
                let names = if let Some(gc) = args["gc_id"].as_str() {
                    vec![json!(gc)]
                } else {
                    self.owner_call(
                        "get_cancel_graph_calls",
                        vec![args["session_id"].clone()],
                        json!({}),
                    )?
                    .as_array()
                    .cloned()
                    .unwrap_or_default()
                };
                if names.is_empty() {
                    return Ok(json!([]));
                }
                let results = self.pipeline(
                    names
                        .iter()
                        .map(|gc| {
                            (
                                "hgetall",
                                vec![json!(key(
                                    "cancel_gc",
                                    s(args, "session_id"),
                                    gc.as_str().unwrap_or_default()
                                ))],
                                json!({}),
                            )
                        })
                        .collect(),
                    false,
                    true,
                )?;
                let mut endpoints = vec![];
                for fields in results.as_array().into_iter().flatten() {
                    for (field, raw) in fields.as_object().into_iter().flatten() {
                        if field == "__graph__" {
                            continue;
                        }
                        if let Some(raw) = raw.as_str() {
                            if let Ok(endpoint) = serde_json::from_str::<Value>(raw) {
                                if endpoint.is_object()
                                    && endpoint["session_id"] == args["session_id"]
                                {
                                    endpoints.push(endpoint);
                                }
                            }
                        }
                    }
                }
                Ok(json!(endpoints))
            }
            "remove_cancel_graph_call" => self.pipeline(
                vec![
                    (
                        "delete",
                        vec![json!(key(
                            "cancel_gc",
                            s(args, "session_id"),
                            s(args, "gc_id")
                        ))],
                        json!({}),
                    ),
                    (
                        "srem",
                        vec![
                            json!(format!("omni:cancel_session:{}", s(args, "session_id"))),
                            args["gc_id"].clone(),
                        ],
                        json!({}),
                    ),
                ],
                true,
                false,
            ),
            "get_route_path" | "get_route_candidates" => {
                self.route(args, method == "get_route_candidates")
            }
            "_load_role_from_redis" => self.load_role(
                s(args, "role_name"),
                args["filter_unhealthy"].as_bool().unwrap_or(true),
            ),
            "_load_all_roles_from_redis" => {
                self.load_all(args["filter_unhealthy"].as_bool().unwrap_or(true))
            }
            "_refresh_role_cache" | "refresh_role_cache" => {
                let roles = self.owner_call("_load_all_roles_from_redis", vec![], json!({}))?;
                *self.cache.lock().unwrap() = roles;
                Ok(Value::Null)
            }
            "get_roles_by_name" => {
                let role = s(args, "role_name");
                if self.config["query_interval"].as_f64().unwrap_or(-1.0) > 0.0 {
                    if let Some(cached) = self.cache.lock().unwrap().get(role) {
                        return Ok(cached.clone());
                    }
                }
                let loaded =
                    self.owner_call("_load_role_from_redis", vec![json!(role)], json!({}))?;
                if self.config["query_interval"].as_f64().unwrap_or(-1.0) > 0.0
                    && loaded.as_object().is_some_and(|roles| !roles.is_empty())
                {
                    self.cache.lock().unwrap()[role] = loaded.clone();
                }
                Ok(loaded)
            }
            "get_all_roles" => {
                let cached = self.cache.lock().unwrap().clone();
                if self.config["query_interval"].as_f64().unwrap_or(-1.0) > 0.0
                    && cached.as_object().is_some_and(|roles| !roles.is_empty())
                {
                    Ok(cached)
                } else {
                    self.owner_call("_load_all_roles_from_redis", vec![], json!({}))
                }
            }
            "get_all_ttl_alive_roles" => self.owner_call(
                "_load_all_roles_from_redis",
                vec![],
                json!({"filter_unhealthy":false}),
            ),
            "get_role_meta" | "get_role_address" => {
                let roles = self.owner_call(
                    "get_roles_by_name",
                    vec![args["role_name"].clone()],
                    json!({}),
                )?;
                let meta = args["instance_id"]
                    .as_str()
                    .and_then(|name| roles.get(name))
                    .or_else(|| {
                        if args["instance_id"].is_null() {
                            roles.as_object().and_then(|roles| roles.values().next())
                        } else {
                            None
                        }
                    });
                if method == "get_role_meta" {
                    Ok(meta.cloned().unwrap_or(Value::Null))
                } else {
                    Ok(meta
                        .map(|meta| json!(format!("{}:{}", s(meta, "ip"), n(meta, "port", 0))))
                        .unwrap_or(Value::Null))
                }
            }
            "get_roles_addresses" | "get_memory_manager_addresses" => {
                let roles = self.owner_call(
                    "get_roles_by_name",
                    vec![args["role_name"].clone()],
                    json!({}),
                )?;
                let roles = roles.as_object().cloned().unwrap_or_default();
                if method == "get_memory_manager_addresses" {
                    Ok(json!(roles
                        .values()
                        .map(|meta| json!([meta["ip"], meta["port"]]))
                        .collect::<Vec<_>>()))
                } else {
                    Ok(Value::Object(
                        roles
                            .iter()
                            .map(|(name, meta)| {
                                (
                                    name.clone(),
                                    json!(format!("{}:{}", s(meta, "ip"), n(meta, "port", 0))),
                                )
                            })
                            .collect(),
                    ))
                }
            }
            "get_all_active_memory_manager_addresses" => {
                let roles = self.owner_call("_load_all_roles_from_redis", vec![], json!({}))?;
                let mut addresses = std::collections::BTreeSet::new();
                for (role, instances) in roles.as_object().into_iter().flatten() {
                    if role == "memory_manager" || role.starts_with("memory_manager_") {
                        for instance in instances
                            .as_object()
                            .into_iter()
                            .flat_map(|instances| instances.values())
                        {
                            addresses
                                .insert((s(instance, "ip").to_owned(), n(instance, "port", 0)));
                        }
                    }
                }
                Ok(json!(addresses))
            }
            "batch_get_mm_info" => {
                let addresses = args["ip_port_list"].as_array().cloned().unwrap_or_default();
                if addresses.is_empty() {
                    return Ok(json!([]));
                }
                let queried = self.pipeline(
                    addresses
                        .iter()
                        .map(|addr| {
                            (
                                "hgetall",
                                vec![json!(format!(
                                    "omni:mm_map:{}:{}",
                                    addr[0].as_str().unwrap_or_default(),
                                    addr[1]
                                ))],
                                json!({}),
                            )
                        })
                        .collect(),
                    false,
                    true,
                );
                let results = match queried {
                    Ok(raw) => raw,
                    Err(failure) => {
                        return omni_native_runtime::bindings::python::with_python(|py| {
                            ordinary(
                                py,
                                failure,
                                json!(addresses
                                    .iter()
                                    .map(|addr| json!([addr, [null, null]]))
                                    .collect::<Vec<_>>()),
                            )
                        })
                    }
                };
                Ok(json!(addresses
                    .iter()
                    .zip(results.as_array().into_iter().flatten())
                    .map(|(addr, data)| {
                        let port = data["mm_port"]
                            .as_str()
                            .filter(|raw| !raw.is_empty())
                            .and_then(|raw| raw.parse::<i64>().ok());
                        let ipc = data["mm_ipc_path"].as_str().filter(|raw| !raw.is_empty());
                        json!([addr, [port, ipc]])
                    })
                    .collect::<Vec<_>>()))
            }
            "set_kv" | "delete_kv" => {
                let operation = if method == "set_kv" {
                    self.write(
                        "set",
                        vec![args["key"].clone(), args["value"].clone()],
                        json!({"ex":args["ttl"]}),
                    )
                } else {
                    self.write("delete", vec![args["key"].clone()], json!({}))
                };
                match operation {
                    Ok(()) => Ok(json!(true)),
                    Err(failure) => omni_native_runtime::bindings::python::with_python(|py| ordinary(py, failure, json!(false))),
                }
            }
            "get_kv" | "list_len" => match self.sdk(
                if method == "get_kv" { "get" } else { "llen" },
                vec![args["key"].clone()],
                json!({}),
            ) {
                Ok(raw) => Ok(raw),
                Err(failure) => omni_native_runtime::bindings::python::with_python(|py| ordinary(py, failure, Value::Null)),
            },
            "batch_delete_kv" => {
                let keys = keys(args);
                if keys.is_empty() {
                    return Ok(json!({}));
                }
                let success = match self.write("delete", keys.clone(), json!({})) {
                    Ok(()) => true,
                    Err(failure) => {
                        omni_native_runtime::bindings::python::with_python(|py| ordinary(py, failure, json!(false)))?;
                        false
                    }
                };
                Ok(fields(&keys, &vec![json!(success); keys.len()]))
            }
            "batch_get_kv" => {
                let keys = keys(args);
                if keys.is_empty() {
                    return Ok(json!({}));
                }
                let results = match self.pipeline(
                    keys.iter()
                        .map(|key| ("get", vec![key.clone()], json!({})))
                        .collect(),
                    false,
                    true,
                ) {
                    Ok(results) => results,
                    Err(failure) => {
                        return omni_native_runtime::bindings::python::with_python(|py| {
                            ordinary(py, failure, fields(&keys, &vec![Value::Null; keys.len()]))
                        })
                    }
                };
                Ok(fields(&keys, results.as_array().map_or(&[], Vec::as_slice)))
            }
            "scan_kv_by_prefix" | "get_kv_by_prefix" => {
                let names =
                    match self.scan(&format!("{}*", s(args, "prefix")), n(args, "count", 200)) {
                        Ok(names) => names,
                        Err(failure) => {
                            return omni_native_runtime::bindings::python::with_python(|py| {
                                ordinary(
                                    py,
                                    failure,
                                    if method == "scan_kv_by_prefix" {
                                        json!([])
                                    } else {
                                        json!({})
                                    },
                                )
                            })
                        }
                    };
                if method == "scan_kv_by_prefix" {
                    return Ok(json!(names));
                }
                if names.is_empty() {
                    return Ok(json!({}));
                }
                let results = match self.pipeline(
                    names
                        .iter()
                        .map(|key| ("get", vec![key.clone()], json!({})))
                        .collect(),
                    false,
                    true,
                ) {
                    Ok(raw) => raw,
                    Err(failure) => return omni_native_runtime::bindings::python::with_python(|py| ordinary(py, failure, json!({}))),
                };
                Ok(fields(
                    &names,
                    results.as_array().map_or(&[], Vec::as_slice),
                ))
            }
            "list_append" | "list_set" => {
                let encoded = |raw: &Value| -> PyResult<String> {
                    omni_native_runtime::bindings::python::with_python(|py| sdk_encode_element(py, object(py, raw)?.bind(py)))
                };
                let mut commands = vec![];
                if method == "list_set" {
                    commands.push(("delete", vec![args["key"].clone()], json!({})));
                }
                let values = if method == "list_append" {
                    vec![args["value"].clone()]
                } else {
                    args["values"].as_array().cloned().unwrap_or_default()
                };
                if !values.is_empty() {
                    let mut push = vec![args["key"].clone()];
                    for raw in values {
                        push.push(json!(encoded(&raw)?));
                    }
                    commands.push(("rpush", push, json!({})));
                    commands.push((
                        "expire",
                        vec![args["key"].clone(), args["ttl"].clone()],
                        json!({}),
                    ));
                }
                match self.pipeline(commands, false, false) {
                    Ok(_) => Ok(json!(true)),
                    Err(failure) => omni_native_runtime::bindings::python::with_python(|py| ordinary(py, failure, json!(false))),
                }
            }
            "list_get" | "batch_list_get" => {
                let keys = if method == "list_get" {
                    vec![args["key"].clone()]
                } else {
                    keys(args)
                };
                if keys.is_empty() {
                    return Ok(json!({}));
                }
                let query = if method == "list_get" {
                    self.sdk(
                        "lrange",
                        vec![
                            keys[0].clone(),
                            json!(n(args, "start", 0)),
                            json!(n(args, "end", -1)),
                        ],
                        json!({}),
                    )
                    .map(|raw| json!([raw]))
                } else {
                    self.pipeline(
                        keys.iter()
                            .map(|key| {
                                (
                                    "lrange",
                                    vec![
                                        key.clone(),
                                        json!(n(args, "start", 0)),
                                        json!(n(args, "end", -1)),
                                    ],
                                    json!({}),
                                )
                            })
                            .collect(),
                        false,
                        true,
                    )
                };
                let decoded = query.and_then(|raw| {
                    raw.as_array()
                        .ok_or_else(|| error("Redis list reply is not a sequence"))?
                        .iter()
                        .map(|list| {
                            let rows = list
                                .as_array()
                                .ok_or_else(|| error("Redis list reply is not a sequence"))?;
                            rows.iter()
                                .map(|raw| {
                                    omni_native_runtime::bindings::python::with_python(|py| {
                                        value(
                                            py,
                                            sdk_decode_element(
                                                py,
                                                raw.as_str().unwrap_or_default(),
                                                s(args, "value_type"),
                                            )?
                                            .bind(py),
                                        )
                                    })
                                })
                                .collect::<PyResult<Vec<_>>>()
                                .map(|rows| json!(rows))
                        })
                        .collect::<PyResult<Vec<_>>>()
                });
                match decoded {
                    Ok(rows) => {
                        if method == "list_get" {
                            Ok(rows.into_iter().next().unwrap_or_else(|| json!([])))
                        } else {
                            Ok(fields(&keys, &rows))
                        }
                    }
                    Err(failure) => omni_native_runtime::bindings::python::with_python(|py| {
                        ordinary(
                            py,
                            failure,
                            if method == "list_get" {
                                Value::Null
                            } else {
                                fields(&keys, &vec![Value::Null; keys.len()])
                            },
                        )
                    }),
                }
            }
            _ => Err(PyValueError::new_err(format!(
                "unsupported injected Redis SDK registry operation {method}"
            ))),
        }
    }
}
#[pymethods]
impl PythonSdkRegistry {
    #[new]
    #[pyo3(signature=(owner,config=None))]
    fn new(py: Python<'_>, owner: Py<PyAny>, config: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        Ok(Self {
            owner: py
                .import("weakref")?
                .getattr("ref")?
                .call1((owner,))?
                .unbind(),
            config: config
                .map(|config| value(py, config))
                .transpose()?
                .unwrap_or_else(|| json!({})),
            cache: Mutex::new(json!({})),
            strategies: Mutex::new(HashMap::new()),
            gate: PreloadSubscribers::reentrant_gate(),
            heartbeat: Mutex::new(None),
            lifecycle: Mutex::new(Lifecycle::default()),
        })
    }
    fn call(&self, py: Python<'_>, method: &str, args: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let args = value(py, args)?;
        let raw = py.without_gil(|| self.execute(method, &args))?;
        object(py, &raw)
    }
    fn call_routes(
        &self,
        py: Python<'_>,
        method: &str,
        args: &Bound<'_, PyDict>,
    ) -> PyResult<Py<PyAny>> {
        if !matches!(method, "get_route_path" | "get_route_candidates") {
            return Err(error("call_routes requires a route operation"));
        }
        let (args, values) = route_object_arguments(py, args)?;
        let raw = py.without_gil(|| {
            self.route_with_values(&args, method == "get_route_candidates", Some(&values))
        })?;
        object(py, &raw)
    }
    fn call_objects(
        &self,
        py: Python<'_>,
        method: &str,
        args: &Bound<'_, PyDict>,
    ) -> PyResult<Py<PyAny>> {
        let get = |name| {
            args.get_item(name)?
                .ok_or_else(|| error(format!("missing {name}")))
        };
        if method == "get_role_meta" {
            let replicas = self
                .owner(py)?
                .call_method1("get_roles_by_name", (get("role_name")?,))?;
            let replicas = replicas.downcast::<PyDict>()?;
            let instance = get("instance_id")?;
            return Ok(if instance.is_none() {
                replicas
                    .values()
                    .get_item(0)
                    .map(Bound::unbind)
                    .unwrap_or_else(|_| py.None())
            } else {
                replicas
                    .get_item(instance)?
                    .map(Bound::unbind)
                    .unwrap_or_else(|| py.None())
            });
        }
        let operation = || -> PyResult<Py<PyAny>> {
            if matches!(method, "list_append" | "list_set") {
                let key: String = get("key")?.extract()?;
                let ttl: i64 = get("ttl")?.extract()?;
                let mut commands = vec![];
                if method == "list_set" {
                    commands.push(("delete", vec![json!(key)], json!({})));
                }
                let raw = if method == "list_append" {
                    vec![get("value")?]
                } else {
                    get("values")?.try_iter()?.collect::<PyResult<Vec<_>>>()?
                };
                if !raw.is_empty() {
                    let mut pushed = vec![json!(key)];
                    for element in raw {
                        pushed.push(json!(sdk_encode_element(py, &element)?));
                    }
                    commands.push(("rpush", pushed, json!({})));
                    commands.push(("expire", vec![json!(key), json!(ttl)], json!({})));
                }
                py.without_gil(|| self.pipeline(commands, false, false))?;
                return Ok(true.into_pyobject(py)?.to_owned().unbind().into_any());
            }
            let batch = method == "batch_list_get";
            let names = if batch {
                get("keys")?.extract::<Vec<String>>()?
            } else {
                vec![get("key")?.extract()?]
            };
            if names.is_empty() {
                return Ok(PyDict::new(py).unbind().into_any());
            }
            let start: i64 = get("start")?.extract()?;
            let end: i64 = get("end")?.extract()?;
            let factory = get("value_type")?;
            let kind = factory.getattr("__name__")?.extract::<String>()?;
            let raw = py.without_gil(|| {
                if batch {
                    self.pipeline(
                        names
                            .iter()
                            .map(|key| {
                                (
                                    "lrange",
                                    vec![json!(key), json!(start), json!(end)],
                                    json!({}),
                                )
                            })
                            .collect(),
                        false,
                        true,
                    )
                } else {
                    self.sdk(
                        "lrange",
                        vec![json!(names[0]), json!(start), json!(end)],
                        json!({}),
                    )
                    .map(|raw| json!([raw]))
                }
            })?;
            let output = PyDict::new(py);
            let mut single = py.None();
            for (name, rows) in names.iter().zip(raw.as_array().into_iter().flatten()) {
                let mut decoded = vec![];
                for element in rows
                    .as_array()
                    .ok_or_else(|| error("Redis list reply is not a sequence"))?
                {
                    let raw = element
                        .as_str()
                        .ok_or_else(|| error("Redis list value is not a string"))?;
                    decoded.push(if matches!(kind.as_str(), "str" | "int" | "float") {
                        sdk_decode_element(py, raw, &kind)?
                    } else {
                        factory.call1((raw,))?.unbind()
                    });
                }
                let values = PyList::new(py, decoded)?.unbind().into_any();
                if batch {
                    output.set_item(name, values)?;
                } else {
                    single = values;
                }
            }
            Ok(if batch {
                output.unbind().into_any()
            } else {
                single
            })
        };
        match operation() {
            Ok(value) => Ok(value),
            Err(failure) if failure.is_instance_of::<PyException>(py) => {
                if matches!(method, "list_append" | "list_set") {
                    Ok(false.into_pyobject(py)?.to_owned().unbind().into_any())
                } else if method == "batch_list_get" {
                    let output = PyDict::new(py);
                    for name in get("keys")?.extract::<Vec<String>>()? {
                        output.set_item(name, py.None())?;
                    }
                    Ok(output.unbind().into_any())
                } else {
                    Ok(py.None())
                }
            }
            Err(failure) => Err(failure),
        }
    }
    fn settings(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        object(py, &self.settings_value())
    }
    fn cache(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let cache = self.cache.lock().unwrap().clone();
        object(py, &cache)
    }
    fn set_cache(&self, py: Python<'_>, raw: &Bound<'_, PyAny>) -> PyResult<()> {
        *self.cache.lock().unwrap() = value(py, raw)?;
        Ok(())
    }
    fn strategy_snapshot(
        &self,
        py: Python<'_>,
    ) -> PyResult<Vec<(String, String, Py<PyAny>, Py<PyAny>)>> {
        // Clone only native/Arc handles under locks; Python conversion and
        // reference counting happen afterwards with the caller's GIL.
        let entries = py.without_gil(|| {
            let entries = self.strategies.lock().unwrap();
            entries
                .iter()
                .filter_map(|(key, entry)| {
                    entry.state.lock().unwrap().ready.as_ref().map(|ready| {
                        (
                            key.role.clone(),
                            key.interface.clone(),
                            key.spec.clone(),
                            ready.strategy.clone(),
                        )
                    })
                })
                .collect::<Vec<_>>()
        });
        entries
            .into_iter()
            .map(|(role, interface, spec, strategy)| {
                Ok((
                    role,
                    interface,
                    crate::python_protocol::to_python(py, &spec)?,
                    strategy.clone_ref(py),
                ))
            })
            .collect()
    }
    fn lock(&self) -> crate::python_subscribers::PythonSubscriberLock {
        crate::python_subscribers::PythonSubscriberLock::new(self.gate.clone())
    }
    fn is_running(&self) -> bool {
        self.lifecycle.lock().unwrap().running
    }
    fn start(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<(PythonSdkThread, Option<PythonSdkThread>)>> {
        let mut life = self.lifecycle.lock().unwrap();
        if life.running {
            return Ok(None);
        }
        life.running = true;
        let heartbeat = SdkThread::spawn(
            self.owner.clone_ref(py),
            "_heartbeat",
            self.config["heartbeat_interval"].as_f64().unwrap_or(0.02),
        )?;
        let interval = self.config["query_interval"].as_f64().unwrap_or(-1.0);
        let query = if interval > 0.0 {
            Some(SdkThread::spawn(
                self.owner.clone_ref(py),
                "_refresh_role_cache",
                interval,
            )?)
        } else {
            None
        };
        life.heartbeat = Some(heartbeat.clone());
        life.query = query.clone();
        Ok(Some((
            PythonSdkThread { inner: heartbeat },
            query.map(|inner| PythonSdkThread { inner }),
        )))
    }
    fn stop(&self, py: Python<'_>) -> PyResult<()> {
        let loops = {
            let mut life = self.lifecycle.lock().unwrap();
            if !life.running {
                return Ok(());
            }
            life.running = false;
            [life.heartbeat.clone(), life.query.clone()]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>()
        };
        for worker in &loops {
            worker.stop();
        }
        py.without_gil(|| -> PyResult<()> {
            for worker in loops {
                worker.join_timeout(Some(2.0)).map_err(error)?;
            }
            Ok(())
        })?;
        let keyed = py
            .import(
                "omni_flow.control_flow.tests.discovery_diagnostics.load_balance_strategy",
            )?
            .getattr("KeyedLoadBalanceStrategy")?;
        let strategies = py.without_gil(|| {
            self.strategies
                .lock()
                .unwrap()
                .values()
                .filter_map(|entry| {
                    entry
                        .state
                        .lock()
                        .unwrap()
                        .ready
                        .as_ref()
                        .map(|ready| omni_native_runtime::bindings::python::with_python(|py| ready.strategy.clone_ref(py)))
                })
                .collect::<Vec<_>>()
        });
        for strategy in strategies {
            if strategy.bind(py).is_instance(&keyed)? {
                strategy.call_method0(py, "stop")?;
            }
        }
        let owner = self.owner(py)?;
        if let Some(seed) = owner
            .getattr("__dict__")?
            .downcast::<PyDict>()?
            .get_item("_sdk_strategy_seed")?
        {
            for interfaces in seed.call_method0("values")?.try_iter()? {
                for strategies in interfaces?.call_method0("values")?.try_iter()? {
                    for strategy in strategies?.call_method0("values")?.try_iter()? {
                        let strategy = strategy?;
                        if strategy.is_instance(&keyed)? {
                            strategy.call_method0("stop")?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
impl Drop for PythonSdkRegistry {
    fn drop(&mut self) {
        let life = self.lifecycle.get_mut().unwrap();
        for worker in [&life.heartbeat, &life.query].into_iter().flatten() {
            worker.stop();
        }
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonSdkRegistry>()?;
    module.add_class::<PythonSdkThread>()?;
    module.add_function(wrap_pyfunction!(sdk_encode_element, module)?)?;
    module.add_function(wrap_pyfunction!(sdk_decode_element, module)?)?;
    module.add_function(wrap_pyfunction!(sdk_resolve_route_key, module)?)?;
    module.add_function(wrap_pyfunction!(sdk_make_strategy, module)?)
}
