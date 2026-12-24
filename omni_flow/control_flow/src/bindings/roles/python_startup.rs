//! Graph/registry object boundary; launch arithmetic and the wait loop are native.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::python_protocol::{from_python, to_python};
use crate::roles::startup::{effective_dp_size, explicit_local_dp_size, StartupBarrier};
use pyo3::{
    exceptions::{PyRuntimeError, PyTimeoutError, PyValueError},
    prelude::*,
};
fn error(error: crate::Error) -> PyErr {
    match error {
        crate::Error::RpcTimeout(message) => PyTimeoutError::new_err(message),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}
#[pyfunction]
#[pyo3(signature=(dp_size,node_rank,node_world_size,only_master_serve=None,only_master_server=None,local_dp_ranks=None))]
fn role_effective_dp_size(
    dp_size: i64,
    node_rank: i64,
    node_world_size: i64,
    only_master_serve: Option<bool>,
    only_master_server: Option<bool>,
    local_dp_ranks: Option<Vec<i64>>,
) -> PyResult<i64> {
    if let Some(ranks)=local_dp_ranks {
        if only_master_serve.is_some() || only_master_server.is_some() {
            return Err(PyValueError::new_err("explicit DP placement conflicts with master-only flags"));
        }
        return explicit_local_dp_size(dp_size,node_rank,node_world_size,&ranks).map_err(error);
    }
    effective_dp_size(
        dp_size,
        node_rank,
        node_world_size,
        only_master_serve,
        only_master_server,
    )
    .map_err(error)
}
#[pyclass(
    name = "StartupBarrier",
    module = "omni_flow.control_flow._native"
)]
struct PythonStartupBarrier {
    barrier: StartupBarrier,
}
#[pymethods]
impl PythonStartupBarrier {
    #[new]
    fn new(role: &str, graphs: &Bound<'_, PyAny>, resources: &Bound<'_, PyAny>) -> PyResult<Self> {
        let graphs = from_python(graphs)?;
        let resources = from_python(resources)?;
        Ok(Self {
            barrier: StartupBarrier::from_graphs(role, &graphs, &resources).map_err(error)?,
        })
    }
    #[getter]
    fn empty(&self) -> bool {
        self.barrier.expected.is_empty()
    }
    fn wait_registry(
        &self,
        py: Python<'_>,
        registry: &crate::python_discovery::NativeServiceRegistry,
        timeout_s: f64,
        poll_interval_s: f64,
    ) -> PyResult<()> {
        let registry = registry.registry();
        py.without_gil(|| {
            self.barrier.wait(timeout_s, poll_interval_s, |role| {
                registry
                    .load_role_from_redis(role, true)
                    .map(|roles| roles.len())
                    .map_err(|e| crate::Error::Runtime(e.to_string()))
            })
        })
        .map_err(error)
    }
    fn wait_callback(
        &self,
        py: Python<'_>,
        callback: Py<PyAny>,
        timeout_s: f64,
        poll_interval_s: f64,
    ) -> PyResult<()> {
        py.without_gil(|| {
            self.barrier.wait(timeout_s, poll_interval_s, |role| {
                omni_native_runtime::bindings::python::with_python(|py| {
                    callback
                        .call1(py, (role,))
                        .and_then(|result| result.bind(py).len())
                        .map_err(|e| crate::Error::Runtime(e.to_string()))
                })
            })
        })
        .map_err(error)
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(role_is_alive, module)?)?;
    module.add_function(wrap_pyfunction!(role_send_timeout_ms, module)?)?;
    module.add_function(wrap_pyfunction!(role_environment_paths, module)?)?;
    module.add_function(wrap_pyfunction!(role_environment_values, module)?)?;
    module.add_function(wrap_pyfunction!(role_merge_environment, module)?)?;
    module.add_class::<PythonStartupBarrier>()?;
    module.add_function(wrap_pyfunction!(role_effective_dp_size, module)?)?;
    Ok(())
}

#[pyfunction]
fn role_is_alive(
    started: bool,
    server_running: bool,
    server_threads: Vec<bool>,
    cleaner_enabled: bool,
    cleaner_alive: bool,
) -> bool {
    !started
        || ((!server_running || server_threads.into_iter().all(|alive| alive))
            && (!cleaner_enabled || cleaner_alive))
}

#[pyfunction]
#[pyo3(signature=(value=None))]
fn role_send_timeout_ms(value: Option<&str>) -> PyResult<u64> {
    let seconds = value
        .unwrap_or("600")
        .trim()
        .parse::<f64>()
        .map_err(|_| PyValueError::new_err("send_timeout must be a positive finite number"))?;
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err(PyValueError::new_err(
            "send_timeout must be a positive finite number",
        ));
    }
    Ok((seconds * 1000.0) as u64)
}

#[pyfunction]
fn role_environment_paths(py: Python<'_>, environment: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let paths = crate::roles::startup::environment_paths(&from_python(environment)?)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    to_python(py, &paths)
}
#[pyfunction]
fn role_environment_values(
    py: Python<'_>,
    environment: &Bound<'_, PyAny>,
    global_config: &Bound<'_, PyAny>,
    resources: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let values = crate::roles::startup::environment_values(
        &from_python(environment)?,
        &from_python(global_config)?,
        &from_python(resources)?,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    to_python(py, &values)
}
#[pyfunction]
fn role_merge_environment<'py>(
    base: &Bound<'py, pyo3::types::PyDict>,
    overrides: &Bound<'py, pyo3::types::PyDict>,
    skip_existing_none: bool,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let output = base.copy()?;
    for (key, value) in overrides.iter() {
        if !skip_existing_none || !value.is_none() || !output.contains(&key)? {
            output.set_item(key, value)?;
        }
    }
    Ok(output)
}
