//! Existing Redis SDK argument/opaque-handle boundary; algorithms live in Rust.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::discovery::sdk_balance::{self, Kind, RedisSdk, SdkBalance};
use crate::discovery::{
    balance::RouteAddress,
    codec::{self, ListElement, ListValueType},
    utils::{self, RoleMeta},
};
use crate::python_protocol::{from_python, to_python};
use crate::{Error, Result};
use indexmap::IndexMap;
use num_bigint::BigInt;
use pyo3::{
    exceptions::{PyAssertionError, PyNotImplementedError, PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyDict, PyTuple},
};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    str::FromStr,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
};
struct PythonRedisSdk {
    redis: Py<PyAny>,
    scripts: Mutex<Vec<Py<PyAny>>>,
    errors: Mutex<HashMap<String, PyErr>>,
    serial: AtomicU64,
}
impl PythonRedisSdk {
    fn restore(&self, error: Error) -> PyErr {
        self.errors
            .lock()
            .unwrap()
            .remove(&error.to_string())
            .unwrap_or_else(|| match error {
                Error::Protocol(message) => PyAssertionError::new_err(message),
                Error::Runtime(message) if message == "balance strategy is abstract" => {
                    PyNotImplementedError::new_err(())
                }
                error => PyRuntimeError::new_err(error.to_string()),
            })
    }
    fn register_scripts(&self) -> PyResult<()> {
        omni_native_runtime::bindings::python::with_python(|py| {
            let scripts = [
                sdk_balance::GET_MIN,
                sdk_balance::RELEASE,
                sdk_balance::RELEASE_BY_KEY,
            ]
            .iter()
            .map(|script| self.redis.call_method1(py, "register_script", (script,)))
            .collect::<PyResult<Vec<_>>>()?;
            let previous = std::mem::replace(&mut *self.scripts.lock().unwrap(), scripts);
            drop(previous);
            Ok(())
        })
    }
}
impl RedisSdk for PythonRedisSdk {
    fn command(&self, name: &str, input: Value) -> Result<Value> {
        omni_native_runtime::bindings::python::with_python(|py| -> PyResult<Value> {
            let args = to_python(py, &input)?;
            let dict = args.bind(py).downcast::<PyDict>()?;
            let redis = self.redis.bind(py);
            let kwargs = PyDict::new(py);
            let value = match name {
                "scan" => {
                    kwargs.set_item("match", dict.get_item("match")?.unwrap())?;
                    kwargs.set_item("count", 200)?;
                    redis.call_method(
                        "scan",
                        (dict.get_item("cursor")?.unwrap(),),
                        Some(&kwargs),
                    )?
                }
                "hmget" => {
                    let raw = redis.call_method1(
                        "hmget",
                        (
                            dict.get_item("key")?.unwrap(),
                            "dest_ip",
                            "dest_port",
                            "dest_dp_idx",
                        ),
                    )?;
                    let ip = raw.get_item(0)?;
                    if ip.is_none() {
                        return Ok(json!([null, null, null]));
                    }
                    let integer = py.import("builtins")?.getattr("int")?;
                    let port: serde_json::Number = integer
                        .call1((raw.get_item(1)?,))?
                        .str()?
                        .to_str()?
                        .parse::<serde_json::Number>()
                        .map_err(|error| PyValueError::new_err(format!("{error}")))?;
                    let dp: serde_json::Number = integer
                        .call1((raw.get_item(2)?,))?
                        .str()?
                        .to_str()?
                        .parse::<serde_json::Number>()
                        .map_err(|error| PyValueError::new_err(format!("{error}")))?;
                    return Ok(json!([ip.str()?.to_str()?, port, dp]));
                }
                "delete" => {
                    let keys = dict.get_item("keys")?.unwrap();
                    let tuple = PyTuple::new(py, keys.try_iter()?.collect::<PyResult<Vec<_>>>()?)?;
                    redis.call_method("delete", tuple, None)?;
                    return Ok(Value::Null);
                }
                "expire" => {
                    redis.call_method1(
                        "expire",
                        (
                            dict.get_item("key")?.unwrap(),
                            dict.get_item("ttl")?.unwrap(),
                        ),
                    )?;
                    return Ok(Value::Null);
                }
                "pipeline" => {
                    kwargs.set_item("transaction", dict.get_item("transaction")?.unwrap())?;
                    let pipeline = redis.call_method("pipeline", (), Some(&kwargs))?;
                    for command in dict.get_item("commands")?.unwrap().try_iter()? {
                        let command = command?;
                        let command = command.downcast::<PyDict>()?;
                        let method: String = command.get_item("method")?.unwrap().extract()?;
                        let args = command.get_item("args")?.unwrap();
                        let args =
                            PyTuple::new(py, args.try_iter()?.collect::<PyResult<Vec<_>>>()?)?;
                        let raw_kwargs = command.get_item("kwargs")?.unwrap();
                        let command_kwargs = raw_kwargs.downcast::<PyDict>()?;
                        pipeline.call_method(method.as_str(), args, Some(command_kwargs))?;
                    }
                    pipeline.call_method0("execute")?;
                    return Ok(Value::Null);
                }
                "script_get_min" | "script_release" | "script_release_by_key" => {
                    let index = match name {
                        "script_get_min" => 0,
                        "script_release" => 1,
                        _ => 2,
                    };
                    let script = self
                        .scripts
                        .lock()
                        .unwrap()
                        .get(index)
                        .ok_or_else(|| PyRuntimeError::new_err("Redis scripts not registered"))?
                        .clone_ref(py);
                    let raw = script.bind(py).call((), Some(dict))?;
                    if index != 0 {
                        return Ok(Value::Null);
                    }
                    let index: i64 = py
                        .import("builtins")?
                        .getattr("int")?
                        .call1((raw,))?
                        .extract()?;
                    return Ok(json!(index));
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown SDK Redis command {name}"
                    )))
                }
            };
            from_python(&value)
        })
        .map_err(|error| {
            let serial = self.serial.fetch_add(1, Ordering::Relaxed);
            let native = Error::Runtime(format!("Python Redis SDK callback {serial}: {error}"));
            self.errors
                .lock()
                .unwrap()
                .insert(native.to_string(), error);
            native
        })
    }
}
#[pyclass(
    name = "RedisSDKBalance",
    module = "omni_flow.control_flow._native"
)]
struct PythonSdkBalance {
    state: SdkBalance,
    sdk: Arc<PythonRedisSdk>,
}
#[pymethods]
impl PythonSdkBalance {
    #[new]
    #[pyo3(signature=(kind,roles,redis,role="",interface="",session_ttl=300.0))]
    fn new(
        py: Python<'_>,
        kind: &str,
        roles: &Bound<'_, PyAny>,
        redis: Py<PyAny>,
        role: &str,
        interface: &str,
        session_ttl: f64,
    ) -> PyResult<Self> {
        let kind = match kind {
            "RoundRobin" => Kind::RoundRobin,
            "Broadcast" => Kind::Broadcast,
            "Keyed" => Kind::Keyed,
            "Abstract" => Kind::Abstract,
            _ => return Err(PyValueError::new_err("unknown balance strategy")),
        };
        let roles: IndexMap<String, RoleMeta> = role_values(kind, roles)?;
        let sdk = Arc::new(PythonRedisSdk {
            redis,
            scripts: Mutex::new(vec![]),
            errors: Mutex::new(HashMap::new()),
            serial: AtomicU64::new(1),
        });
        let state = SdkBalance::new(kind, role.into(), interface.into(), session_ttl);
        if kind != Kind::Abstract {
            py.without_gil(|| state.update_role(&roles, sdk.as_ref()))
                .map_err(|error| sdk.restore(error))?;
        }
        if kind == Kind::Keyed {
            sdk.register_scripts()?;
        }
        Ok(Self { state, sdk })
    }
    fn update_role(&self, py: Python<'_>, roles: &Bound<'_, PyAny>) -> PyResult<()> {
        let roles = role_values(self.state.kind, roles)?;
        py.without_gil(|| self.state.update_role(&roles, self.sdk.as_ref()))
            .map_err(|error| self.sdk.restore(error))
    }
    fn balance(
        &self,
        py: Python<'_>,
        session: &str,
        count: i64,
    ) -> PyResult<Option<Vec<RouteAddress>>> {
        py.without_gil(|| self.state.balance(session, count, self.sdk.as_ref()))
            .map_err(|error| self.sdk.restore(error))
    }
    fn release_session(&self, py: Python<'_>, session: &str) -> PyResult<()> {
        py.without_gil(|| self.state.release_session(session, self.sdk.as_ref()))
            .map_err(|error| self.sdk.restore(error))
    }
    fn rebuild_counts(&self, py: Python<'_>) -> PyResult<()> {
        py.without_gil(|| self.state.rebuild_counts(self.sdk.as_ref()))
            .map_err(|error| self.sdk.restore(error))
    }
    fn snapshot(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value = py
            .without_gil(|| self.state.snapshot())
            .map_err(|error| self.sdk.restore(error))?;
        to_python(py, &value)
    }
    fn set_slots(&self, py: Python<'_>, raw: &Bound<'_, PyAny>) -> PyResult<()> {
        let slots = from_python(raw)?;
        py.without_gil(|| self.state.set_slots(slots));
        Ok(())
    }
    fn set_valid(&self, py: Python<'_>, raw: &Bound<'_, PyAny>) -> PyResult<()> {
        let slots = from_python(raw)?;
        py.without_gil(|| self.state.set_valid(slots));
        Ok(())
    }
    fn script(&self, py: Python<'_>, index: usize) -> PyResult<Py<PyAny>> {
        self.sdk
            .scripts
            .lock()
            .unwrap()
            .get(index)
            .map(|script| script.clone_ref(py))
            .ok_or_else(|| PyValueError::new_err("script index out of range"))
    }
    fn lock(&self) -> crate::python_subscribers::PythonSubscriberLock {
        crate::python_subscribers::PythonSubscriberLock::new(self.state.lock_owner())
    }
}

fn role_values(kind: Kind, roles: &Bound<'_, PyAny>) -> PyResult<IndexMap<String, RoleMeta>> {
    if kind == Kind::Abstract {
        // The abstract SDK does not inspect roles in construction or before
        // update_role raises its native NotImplementedError.
        return Ok(IndexMap::new());
    }
    let mut projected = IndexMap::new();
    // Keep the original live values() iterator and property access order.
    // No __dict__ traversal: metadata unrelated to routing is not consumed.
    for (index, role) in roles.call_method0("values")?.try_iter()?.enumerate() {
        let role = role?;
        let size = role.getattr("dp_size")?;
        if size.le(0)? {
            continue;
        }
        let ip = role.getattr("ip")?;
        let port = role.getattr("port")?;
        let size = if kind == Kind::Broadcast {
            None
        } else {
            Some(role.getattr("dp_size")?)
        };
        let ipc_path = role.getattr("ipc_path")?;
        projected.insert(
            index.to_string(),
            RoleMeta {
                deployment:None,load_policy:None,
                service_version: None,
                name: String::new(),
                ip: from_python(&ip)?,
                port: from_python(&port)?,
                instance_id: String::new(),
                dp_size: size.as_ref().map(from_python).transpose()?.unwrap_or(1),
                node_world_size: 1,
                node_rank: 0,
                status: "healthy".into(),
                ipc_path: from_python(&ipc_path)?,
                heartbeat_ts: None,
                boot_id: String::new(),
                load: None, memory_manager:None,
            },
        );
    }
    Ok(projected)
}

/// Public metadata is a Python DTO, not a network address or resource counter.
/// Preserve its field values rather than narrowing them through Core RoleMeta.
#[pyfunction]
fn sdk_role_meta_from_dict(
    py: Python<'_>,
    cls: &Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    if data.is_none() || data.is_instance(cls)? {
        return Ok(data.clone().unbind());
    }
    let fields = cls.getattr("__dataclass_fields__")?;
    let projected = PyDict::new(py);
    for item in data.call_method0("items")?.try_iter()? {
        let item = item?;
        let name = item.get_item(0)?;
        if fields.contains(&name)? {
            projected.set_item(name, item.get_item(1)?)?;
        }
    }
    Ok(cls.call((), Some(&projected))?.unbind())
}

#[pyfunction]
fn sdk_role_meta_is_healthy(
    role: &Bound<'_, PyAny>,
    time_now: &Bound<'_, PyAny>,
    timeout_seconds: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    if role.getattr("status")?.eq("dead")? {
        return Ok(false);
    }
    let heartbeat = role.getattr("heartbeat_ts")?;
    if heartbeat.is_none() {
        return Ok(false);
    }
    Ok(!time_now.sub(heartbeat)?.gt(timeout_seconds)?)
}

#[pyfunction]
fn discovery_helper(
    py: Python<'_>,
    operation: &str,
    input: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let input = crate::python_sdk_registry::value(py, input)?;
    let value = py.without_gil(|| -> PyResult<Value> {
        let value = match operation {
            "encode_element" => {
                let raw = &input["value"];
                let element = match raw {
                    Value::String(value) => ListElement::String(value.clone()),
                    Value::Bool(value) => ListElement::Bool(*value),
                    Value::Number(value) => {
                        if input["value_type"] == "float" {
                            ListElement::Float(
                                value
                                    .as_f64()
                                    .ok_or_else(|| PyValueError::new_err("invalid float"))?,
                            )
                        } else {
                            ListElement::Integer(
                                BigInt::from_str(&value.to_string())
                                    .map_err(|error| PyValueError::new_err(error.to_string()))?,
                            )
                        }
                    }
                    _ => return Err(PyValueError::new_err("unsupported list element")),
                };
                json!(codec::encode_element(&element)
                    .map_err(|error| PyValueError::new_err(error.to_string()))?)
            }
            "decode_element" => {
                let kind = match input["value_type"].as_str() {
                    Some("int") => ListValueType::Integer,
                    Some("float") => ListValueType::Float,
                    _ => ListValueType::String,
                };
                match codec::decode_element(input["value"].as_str().unwrap_or_default(), kind)
                    .map_err(|error| PyValueError::new_err(error.to_string()))?
                {
                    ListElement::String(value) => json!(value),
                    ListElement::Bool(value) => json!(value),
                    ListElement::Float(value) => json!(value),
                    ListElement::Integer(value) => serde_json::Number::from_str(&value.to_string())
                        .map(Value::Number)
                        .map_err(|error| PyValueError::new_err(error.to_string()))?,
                }
            }
            "resolve_route_key" => json!(utils::resolve_route_key(
                input["route_key"].as_str().unwrap_or_default(),
                input.get("request_meta").filter(|meta| !meta.is_null()),
                input["session_id"].as_str().unwrap_or_default()
            )),
            "role_meta_from_redis" => {
                let data: IndexMap<String, String> = serde_json::from_value(input["data"].clone())
                    .map_err(|error| PyValueError::new_err(error.to_string()))?;
                json!(
                    RoleMeta::from_hash(&data, input["role_name"].as_str().unwrap_or_default())
                        .map_err(|error| PyValueError::new_err(error.to_string()))?
                )
            }
            "role_replicas_hash" => {
                let replicas = serde_json::from_value(input["replicas"].clone())
                    .map_err(|error| PyValueError::new_err(error.to_string()))?;
                json!(utils::role_replicas_hash(&replicas))
            }
            "key" => {
                let kind = input["kind"].as_str().unwrap_or_default();
                let arg = |key: &str| input[key].as_str().unwrap_or_default();
                let port = input["port"].as_i64().unwrap_or_default();
                let dp = input["dp_idx"].as_i64().unwrap_or_default();
                json!(match kind {
                    "sess" =>
                        sdk_balance::session_key(arg("role"), arg("interface"), arg("session_id")),
                    "sess_cnt" =>
                        sdk_balance::count_key(arg("role"), arg("interface"), arg("ip"), port, dp),
                    "sess_scan" => sdk_balance::session_key(arg("role"), arg("interface"), "*"),
                    "cnt_scan" => format!(
                        "{}:{}:{}:*",
                        sdk_balance::COUNT_PREFIX,
                        arg("role"),
                        arg("interface")
                    ),
                    "slot_label" => format!("{}:{port}:{dp}", arg("ip")),
                    "cancel_gc" => format!("omni:cancel_gc:{}:{}", arg("session_id"), arg("gc_id")),
                    "cancel_session" => format!("omni:cancel_session:{}", arg("session_id")),
                    "cancel_mark" =>
                        format!("omni:cancel_mark:{}:{}", arg("session_id"), arg("gc_id")),
                    "role" => format!("omni:role:{}:{}:{port}", arg("role"), arg("ip")),
                    "role_index" => format!("omni:role_index:{}", arg("role")),
                    "role_all_index" => format!("omni:role_all_index:{}", arg("role")),
                    "mm_map" => format!("omni:mm_map:{}:{port}", arg("ip")),
                    _ =>
                        return Err(PyValueError::new_err(format!(
                            "unknown discovery key {kind}"
                        ))),
                })
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown discovery helper {operation}"
                )))
            }
        };
        Ok(value)
    })?;
    to_python(py, &value)
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonSdkBalance>()?;
    module.add_function(wrap_pyfunction!(discovery_helper, module)?)?;
    module.add_function(wrap_pyfunction!(sdk_role_meta_from_dict, module)?)?;
    module.add_function(wrap_pyfunction!(sdk_role_meta_is_healthy, module)?)
}
