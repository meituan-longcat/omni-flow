//! Synchronous startup-only barrier adapter. Discovery is shared with CF/DF.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use std::{collections::HashMap, time::Duration};

#[pyclass(module = "omni_flow.control_flow._native")]
pub struct NativeRedisStartupClient {
    client: crate::StartupClient,
}
impl NativeRedisStartupClient {
    fn query<T: redis::FromRedisValue + Send>(
        &self,
        py: Python<'_>,
        command: redis::Cmd,
    ) -> PyResult<T> {
        py.without_gil(|| {
            self.client
                .query(command)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
        })
    }
}
#[pymethods]
impl NativeRedisStartupClient {
    #[new]
    fn new(connection: &str) -> PyResult<Self> {
        Ok(Self {
            client: crate::StartupClient::new(connection, Duration::from_secs(5))
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        })
    }
    fn incrby(&self, py: Python<'_>, key: &str, count: i64) -> PyResult<i64> {
        let mut c = redis::cmd("INCRBY");
        c.arg(key).arg(count);
        self.query(py, c)
    }
    fn expire(&self, py: Python<'_>, key: &str, seconds: u64) -> PyResult<bool> {
        let mut c = redis::cmd("EXPIRE");
        c.arg(key).arg(seconds);
        self.query(py, c)
    }
    fn get(&self, py: Python<'_>, key: &str) -> PyResult<Option<String>> {
        let mut c = redis::cmd("GET");
        c.arg(key);
        self.query(py, c)
    }
    fn hsetnx(&self, py: Python<'_>, key: &str, field: &str, value: &str) -> PyResult<bool> {
        let mut c = redis::cmd("HSETNX");
        c.arg(key).arg(field).arg(value);
        self.query(py, c)
    }
    fn hget(&self, py: Python<'_>, key: &str, field: &str) -> PyResult<Option<String>> {
        let mut c = redis::cmd("HGET");
        c.arg(key).arg(field);
        self.query(py, c)
    }
    fn hgetall(&self, py: Python<'_>, key: &str) -> PyResult<HashMap<String, String>> {
        let mut c = redis::cmd("HGETALL");
        c.arg(key);
        self.query(py, c)
    }
}
