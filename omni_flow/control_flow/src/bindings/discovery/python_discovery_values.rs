//! Native discovery values retain the registry's typed metadata without dictionary rebuilding.
use super::*;
use crate::discovery::utils::{RoleMeta, RoleRouteCandidate};
use pyo3::basic::CompareOp;

#[pyclass(name = "RoleMeta", module = "omni_flow.control_flow._native")]
#[derive(Clone)]
pub(super) struct NativeRoleMeta {
    pub(super) value: RoleMeta,
}
#[pymethods]
impl NativeRoleMeta {
    #[new]
    #[pyo3(signature=(name, ip, port, instance_id, dp_size, node_world_size=1, node_rank=0, status="healthy", ipc_path=None, heartbeat_ts=None, boot_id=""))]
    fn new(
        name: &str,
        ip: &str,
        port: i64,
        instance_id: &str,
        dp_size: i64,
        node_world_size: i64,
        node_rank: i64,
        status: &str,
        ipc_path: Option<String>,
        heartbeat_ts: Option<f64>,
        boot_id: &str,
    ) -> Self {
        Self {
            value: RoleMeta {
                deployment:None,load_policy:None,
                service_version: None,
                name: name.into(),
                ip: ip.into(),
                port,
                instance_id: instance_id.into(),
                dp_size,
                node_world_size,
                node_rank,
                status: status.into(),
                ipc_path,
                heartbeat_ts,
                boot_id: boot_id.into(),
                load: None, memory_manager:None,
            },
        }
    }
    #[getter]
    fn load_policy(&self)->Option<String> {self.value.load_policy.clone()}
    #[getter]
    fn service_version(&self) -> Option<u64> {
        self.value.service_version
    }
    #[getter]
    fn name(&self) -> String {
        self.value.name.clone()
    }
    #[setter]
    fn set_name(&mut self, value: String) {
        self.value.name = value;
    }
    #[getter]
    fn ip(&self) -> String {
        self.value.ip.clone()
    }
    #[setter]
    fn set_ip(&mut self, value: String) {
        self.value.ip = value;
    }
    #[getter]
    fn port(&self) -> i64 {
        self.value.port.clone()
    }
    #[setter]
    fn set_port(&mut self, value: i64) {
        self.value.port = value;
    }
    #[getter]
    fn instance_id(&self) -> String {
        self.value.instance_id.clone()
    }
    #[setter]
    fn set_instance_id(&mut self, value: String) {
        self.value.instance_id = value;
    }
    #[getter]
    fn dp_size(&self) -> i64 {
        self.value.dp_size.clone()
    }
    #[setter]
    fn set_dp_size(&mut self, value: i64) {
        self.value.dp_size = value;
    }
    #[getter]
    fn node_world_size(&self) -> i64 {
        self.value.node_world_size.clone()
    }
    #[setter]
    fn set_node_world_size(&mut self, value: i64) {
        self.value.node_world_size = value;
    }
    #[getter]
    fn node_rank(&self) -> i64 {
        self.value.node_rank.clone()
    }
    #[setter]
    fn set_node_rank(&mut self, value: i64) {
        self.value.node_rank = value;
    }
    #[getter]
    fn status(&self) -> String {
        self.value.status.clone()
    }
    #[setter]
    fn set_status(&mut self, value: String) {
        self.value.status = value;
    }
    #[getter]
    fn ipc_path(&self) -> Option<String> {
        self.value.ipc_path.clone()
    }
    #[setter]
    fn set_ipc_path(&mut self, value: Option<String>) {
        self.value.ipc_path = value;
    }
    #[getter]
    fn heartbeat_ts(&self) -> Option<f64> {
        self.value.heartbeat_ts.clone()
    }
    #[setter]
    fn set_heartbeat_ts(&mut self, value: Option<f64>) {
        self.value.heartbeat_ts = value;
    }
    #[getter]
    fn boot_id(&self) -> String {
        self.value.boot_id.clone()
    }
    #[setter]
    fn set_boot_id(&mut self, value: String) {
        self.value.boot_id = value;
    }
    #[getter]
    fn load(&self,py:Python<'_>)->PyResult<Py<PyAny>> { to_python(py,&value(&self.value.load)?) }
    #[getter]
    fn memory_manager(&self,py:Python<'_>)->PyResult<Py<PyAny>> {to_python(py,&value(&self.value.memory_manager)?)}
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let out = PyDict::new(py);
        out.set_item("name", self.value.name.clone())?;
        out.set_item("ip", self.value.ip.clone())?;
        out.set_item("port", self.value.port.clone())?;
        out.set_item("instance_id", self.value.instance_id.clone())?;
        out.set_item("dp_size", self.value.dp_size.clone())?;
        out.set_item("node_world_size", self.value.node_world_size.clone())?;
        out.set_item("node_rank", self.value.node_rank.clone())?;
        out.set_item("status", self.value.status.clone())?;
        out.set_item("ipc_path", self.value.ipc_path.clone())?;
        out.set_item("heartbeat_ts", self.value.heartbeat_ts.clone())?;
        out.set_item("boot_id", self.value.boot_id.clone())?;
        if let Some(policy)=&self.value.load_policy {out.set_item("load_policy",policy)?;}
        if self.value.load.is_some() {out.set_item("load",self.load(py)?)?;}
        if self.value.memory_manager.is_some() {out.set_item("memory_manager",self.memory_manager(py)?)?;}
        Ok(out.unbind().into_any())
    }
    fn __richcmp__(
        &self,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(py.NotImplemented());
        };
        let result = match op {
            CompareOp::Eq => self.value == other.value,
            CompareOp::Ne => self.value != other.value,
            _ => return Ok(py.NotImplemented()),
        };
        Ok(result.into_pyobject(py)?.to_owned().unbind().into_any())
    }
    #[staticmethod]
    fn from_dict(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if data.is_none() || data.is_instance_of::<Self>() {
            return Ok(data.clone().unbind());
        }
        let value = RoleMeta {
            deployment:None,load_policy:metadata_default(data,"load_policy",None)?,
            service_version: metadata_default(data, "service_version", None)?,
            name: data.get_item("name")?.extract()?,
            ip: data.get_item("ip")?.extract()?,
            port: data.get_item("port")?.extract()?,
            instance_id: data.get_item("instance_id")?.extract()?,
            dp_size: data.get_item("dp_size")?.extract()?,
            node_world_size: metadata_default(data, "node_world_size", 1)?,
            node_rank: metadata_default(data, "node_rank", 0)?,
            status: metadata_default(data, "status", "healthy".into())?,
            ipc_path: metadata_default(data, "ipc_path", None)?,
            heartbeat_ts: metadata_default(data, "heartbeat_ts", None)?,
            boot_id: metadata_default(data, "boot_id", String::new())?,
            load: from_python(&data.call_method1("get",("load",))?)?,
            memory_manager:from_python(&data.call_method1("get",("memory_manager",))?)?,
        };
        Py::new(py, Self { value }).map(Py::into_any)
    }
    #[staticmethod]
    fn from_json(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        Self::from_dict(py, data)
    }
    #[pyo3(signature=(time_now, timeout_seconds=0.5))]
    fn is_healthy(&self, time_now: f64, timeout_seconds: f64) -> bool {
        self.value.is_healthy(time_now, timeout_seconds)
    }
}
#[pyclass(
    name = "RoleRouteCandidate",
    module = "omni_flow.control_flow._native",
    frozen
)]
#[derive(Clone)]
pub(super) struct NativeRoleRouteCandidate {
    pub(super) value: RoleRouteCandidate,
}
#[pymethods]
impl NativeRoleRouteCandidate {
    #[new]
    #[pyo3(signature=(role, instance_id, boot_id, ip, port, dp_idx, ipc_path=None))]
    fn new(
        role: &str,
        instance_id: &str,
        boot_id: &str,
        ip: &str,
        port: i64,
        dp_idx: i64,
        ipc_path: Option<String>,
    ) -> Self {
        Self {
            value: RoleRouteCandidate {
                role: role.into(),
                instance_id: instance_id.into(),
                boot_id: boot_id.into(),
                ip: ip.into(),
                port,
                dp_idx,
                ipc_path,
            },
        }
    }
    #[getter]
    fn role(&self) -> String {
        self.value.role.clone()
    }
    #[getter]
    fn instance_id(&self) -> String {
        self.value.instance_id.clone()
    }
    #[getter]
    fn boot_id(&self) -> String {
        self.value.boot_id.clone()
    }
    #[getter]
    fn ip(&self) -> String {
        self.value.ip.clone()
    }
    #[getter]
    fn port(&self) -> i64 {
        self.value.port.clone()
    }
    #[getter]
    fn dp_idx(&self) -> i64 {
        self.value.dp_idx.clone()
    }
    #[getter]
    fn ipc_path(&self) -> Option<String> {
        self.value.ipc_path.clone()
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let out = PyDict::new(py);
        out.set_item("role", self.value.role.clone())?;
        out.set_item("instance_id", self.value.instance_id.clone())?;
        out.set_item("boot_id", self.value.boot_id.clone())?;
        out.set_item("ip", self.value.ip.clone())?;
        out.set_item("port", self.value.port.clone())?;
        out.set_item("dp_idx", self.value.dp_idx.clone())?;
        out.set_item("ipc_path", self.value.ipc_path.clone())?;
        Ok(out.unbind().into_any())
    }
    fn __richcmp__(
        &self,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(py.NotImplemented());
        };
        let result = match op {
            CompareOp::Eq => self.value == other.value,
            CompareOp::Ne => self.value != other.value,
            _ => return Ok(py.NotImplemented()),
        };
        Ok(result.into_pyobject(py)?.to_owned().unbind().into_any())
    }
}
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeRoleMeta>()?;
    module.add_class::<NativeRoleRouteCandidate>()
}

fn metadata_default<'py, T: FromPyObject<'py>>(
    data: &Bound<'py, PyAny>,
    name: &str,
    fallback: T,
) -> PyResult<T> {
    match data.get_item(name) {
        Ok(value) => value.extract(),
        Err(error) if error.is_instance_of::<pyo3::exceptions::PyKeyError>(data.py()) => {
            Ok(fallback)
        }
        Err(error) => Err(error),
    }
}
