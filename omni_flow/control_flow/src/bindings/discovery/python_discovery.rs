//! Thin Python-object/PyO3 registry boundary. Redis I/O and routing release the GIL.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::discovery::codec::ListValueType;
use crate::discovery::balance::RouteDecisionCommit;
use crate::discovery::registry::{RegistryConfig, RouteRequests, ServiceRegistry};
use crate::discovery::DiscoveryError;
use crate::python_protocol::{from_python, to_python};
use crate::python_roles::PythonRequestKey;
use indexmap::IndexMap;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
#[path = "python_discovery_values.rs"]
mod metadata;
use metadata::{NativeRoleMeta, NativeRoleRouteCandidate};
use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::Value;

fn parse<T: DeserializeOwned>(value: Value) -> PyResult<T> {
    serde_json::from_value(value).map_err(|error| PyValueError::new_err(error.to_string()))
}
fn field<T: DeserializeOwned>(args: &Value, name: &str) -> PyResult<T> {
    parse(
        args.get(name)
            .cloned()
            .ok_or_else(|| PyValueError::new_err(format!("missing {name}")))?,
    )
}
fn result<T>(value: crate::discovery::Result<T>) -> PyResult<T> {
    value.map_err(|error| match error {
        DiscoveryError::Invalid(_) => PyValueError::new_err(error.to_string()),
        _ => PyRuntimeError::new_err(error.to_string()),
    })
}
fn value<T: Serialize>(value: T) -> PyResult<Value> {
    serde_json::to_value(value).map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pyclass(
    name = "NativeRouteDecision",
    module = "omni_flow.control_flow._native"
)]
pub struct NativeRouteDecision {
    routes: Py<PyAny>,
    pending_commit: Option<RouteDecisionCommit>,
}

#[pymethods]
impl NativeRouteDecision {
    #[getter]
    fn routes(&self, py: Python<'_>) -> Py<PyAny> {
        self.routes.clone_ref(py)
    }
    #[getter]
    fn is_committed(&self) -> bool {
        self.pending_commit
            .as_ref()
            .is_none_or(RouteDecisionCommit::is_committed)
    }
    fn commit(&self, py: Python<'_>) -> PyResult<()> {
        let Some(handle) = self.pending_commit.clone() else {
            return Ok(());
        };
        py.without_gil(|| result(handle.commit()))
    }
    fn commit_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        let handle = self.pending_commit.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move {
                if let Some(handle) = handle {
                    handle.commit_async().await?;
                }
                Ok::<(), DiscoveryError>(())
            },
            |_, py| Ok(py.None()),
            |error| result::<()>(Err(error)).unwrap_err(),
            || Ok(()),
        )
    }
}

#[pyclass(
    name = "NativeServiceRegistry",
    module = "omni_flow.control_flow._native"
)]
pub struct NativeServiceRegistry {
    registry: ServiceRegistry,
}
impl NativeServiceRegistry {
    pub(crate) fn registry(&self) -> ServiceRegistry {
        self.registry.clone()
    }
}

#[pymethods]
impl NativeServiceRegistry {
    /// Pure startup metadata; no socket or Redis operation is performed.
    #[staticmethod]
    fn deployment_member_ip()->PyResult<Option<String>> {
        let registration=result(crate::discovery::deployment::from_env())?;
        registration.as_ref().map(|member|result(member.member_ip()).map(str::to_owned)).transpose()
    }
    #[getter]
    fn service_version(&self) -> Option<u64> {
        self.registry.service_version()
    }
    #[getter]
    fn cluster_id(&self) -> Option<String> {
        self.registry.cluster_id().map(str::to_owned)
    }
    fn evaluate_version_readiness(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let readiness = py
            .without_gil(|| result(self.registry.evaluate_version_readiness()))?;
        let val = serde_json::to_value(&readiness)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &val)
    }
    #[new]
    fn new(py: Python<'_>, config: &Bound<'_, PyAny>) -> PyResult<Self> {
        let raw: Value = from_python(config)?;
        py.without_gil(|| {
            if !raw.is_object() {
                return Err(PyValueError::new_err("registry config must be an object"));
            }
            let base = RegistryConfig::new(
                field::<String>(&raw, "role_name")?,
                field::<String>(&raw, "ip")?,
                field(&raw, "port")?,
                field(&raw, "dp_size")?,
                field::<String>(&raw, "redis_url")?,
            );
            let mut config = value(base)?;
            for (key, entry) in raw.as_object().unwrap() {
                config
                    .as_object_mut()
                    .unwrap()
                    .insert(key.clone(), entry.clone());
            }
            Ok(Self {
                registry: result(ServiceRegistry::new(parse(config)?))?,
            })
        })
    }
    /// Connect with explicit SDK connection fields; URL escaping stays at the native boundary.
    #[staticmethod]
    #[pyo3(signature=(role_name, ip, port, dp_size, node_world_size=1, node_rank=0, redis_host="127.0.0.1", redis_port=6379, redis_db=0, redis_password=None, heartbeat_interval=0.02, query_interval=-1.0, ipc_path=None, memory_manager_port=None, memory_manager_ipc_path=None, register_all_index=false, boot_id="", scheduling=None, redis_connection=None, service_version=None, cluster_id=None))]
    fn connect(
        py: Python<'_>,
        role_name: &str,
        ip: &str,
        port: i64,
        dp_size: i64,
        node_world_size: i64,
        node_rank: i64,
        redis_host: &str,
        redis_port: u16,
        redis_db: i64,
        redis_password: Option<&str>,
        heartbeat_interval: f64,
        query_interval: f64,
        ipc_path: Option<String>,
        memory_manager_port: Option<i64>,
        memory_manager_ipc_path: Option<String>,
        register_all_index: bool,
        boot_id: &str,
        scheduling: Option<&Bound<'_,PyAny>>,
        redis_connection: Option<String>,
        service_version: Option<u64>,
        cluster_id: Option<String>,
    ) -> PyResult<Self> {
        let auth = redis_password
            .map(|password| {
                let escaped: String = password
                    .as_bytes()
                    .iter()
                    .map(|byte| {
                        if byte.is_ascii_alphanumeric() || b"-._~".contains(byte) {
                            (*byte as char).to_string()
                        } else {
                            format!("%{byte:02X}")
                        }
                    })
                    .collect();
                format!(":{escaped}@")
            })
            .unwrap_or_default();
        let config = RegistryConfig {
            deployment:None,
            service_version,
            cluster_id,
            role_name: role_name.into(),
            ip: ip.into(),
            port,
            dp_size,
            node_world_size,
            node_rank,
            redis_url: redis_connection.unwrap_or_else(||format!("redis://{auth}{redis_host}:{redis_port}/{redis_db}")),
            heartbeat_interval,
            query_interval,
            ipc_path,
            memory_manager_port,
            memory_manager_ipc_path,
            register_all_index,
            boot_id: boot_id.into(),
            scheduling: scheduling.map(from_python).transpose()?.unwrap_or_default(),
        };
        py.without_gil(|| {
            Ok(Self {
                registry: result(ServiceRegistry::new(config))?,
            })
        })
    }
    #[pyo3(signature=(admission, memory_service=None, reporting=None, loadbalance=None))]
    fn bind_load_source(&self, admission:&crate::python_roles::PythonRoleAdmission,
        memory_service:Option<&Bound<'_,pyo3::types::PyCapsule>>, reporting:Option<&Bound<'_,PyAny>>,loadbalance:Option<&crate::python_extensions::PythonImplementation>)->PyResult<()> {
        let policy=loadbalance.map(|implementation| {
            if !matches!(implementation.implementation,crate::extensions::Implementation::LoadBalance(_)|crate::extensions::Implementation::NativeLoadBalance(_)) {
                return Err(pyo3::exceptions::PyTypeError::new_err("_interface_loadbalance must be a Rust load_balance implementation"));
            }
            Ok(implementation.name.clone())
        }).transpose()?;
        self.registry.set_load_policy(policy).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let config:crate::discovery::load::ReportingConfig=reporting.map(from_python).transpose()?.unwrap_or_default();
        let service=memory_service.map(omni_native_runtime::bindings::service_abi::import_capsule).transpose()?;
        let admission=admission.admission.clone();
        let dp_size=self.registry.config().dp_size;
        let sequence=std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let registry=self.registry.clone();
        self.registry.set_load_provider(std::sync::Arc::new(move || {
            let service=service.clone();let admission=admission.clone();let config=config.clone();let sequence=sequence.clone();let registry=registry.clone();
            Box::pin(async move {
                let resources=if let Some(service)=service.filter(|_|!matches!(config.source,crate::discovery::load::LoadSource::Requests)) {
                    let request=serde_json::to_vec(&omni_flow_data_flow_v2::sdk::bridge::ClientCommand::Load {dp_size})
                        .map_err(|e|DiscoveryError::Invalid(e.to_string()))?;
                    let response=service.call(&request).await
                        .ok_or_else(||DiscoveryError::Invalid("MM load service stopped".into()))?
                        .map_err(DiscoveryError::Invalid)?;
                    let reply:Value=serde_json::from_slice(&response).map_err(|e|DiscoveryError::Invalid(e.to_string()))?;
                    if reply["status"]!="ok" {return Err(DiscoveryError::Invalid(format!("MM load report: {}",reply["message"])));}
                    reply["data"].clone()
                } else {Value::Null};
                let now=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs_f64();
                let mut report=config.report(sequence.fetch_add(1,std::sync::atomic::Ordering::Relaxed)+1,now,
                    &admission.dp_request_counts(dp_size).map_err(|e|DiscoveryError::Invalid(e.to_string()))?,admission.running_limiter().limit(),dp_size,&resources)?;
                report.running_requests=admission.active_request_count();
                report.queued_requests=admission.pending_count();
                report.waiting_downstream=admission.waiting_downstream_count();
                report.metrics=registry.load_metrics_snapshot();
                let (iface_metrics, iface_digests)=registry.collect_interface_telemetry_async().await;
                report.interface_metrics=iface_metrics;
                report.interface_digests=iface_digests;
                Ok(report)
            })
        }));
        Ok(())
    }
    fn update_load_metrics(&self, metrics: std::collections::BTreeMap<String, f64>) {
        self.registry.update_load_metrics(metrics);
    }
    fn clear_load_metrics(&self) {
        self.registry.clear_load_metrics();
    }
    fn update_interface_load_metrics(&self, interface: &str, metrics: std::collections::BTreeMap<String, f64>) {
        self.registry.update_interface_load_metrics(interface, metrics);
    }
    fn record_interface_metrics(&self, interface: &str, metrics: std::collections::BTreeMap<String, f64>) {
        self.registry.record_interface_metrics(interface, metrics);
    }
    fn register_interface_metrics_service(
        &self,
        interface: &str,
        service: &Bound<'_, pyo3::types::PyCapsule>,
    ) -> PyResult<()> {
        let imported = omni_native_runtime::bindings::service_abi::import_capsule(service)?;
        self.registry
            .register_interface_metrics_service(interface, imported);
        Ok(())
    }
    #[pyo3(signature=(interface=None))]
    fn clear_interface_load_metrics(&self, interface: Option<&str>) {
        self.registry.clear_interface_load_metrics(interface);
    }
    fn current_role_meta(&self, py: Python<'_>) -> PyResult<NativeRoleMeta> {
        py.without_gil(|| result(self.registry.current_role_meta()))
            .map(|value| NativeRoleMeta { value })
    }
    #[getter]
    fn cur_role_meta(&self, py: Python<'_>) -> PyResult<NativeRoleMeta> {
        self.current_role_meta(py)
    }
    #[pyo3(signature=(role_name, instance_id=None))]
    fn get_role_meta(
        &self,
        py: Python<'_>,
        role_name: &str,
        instance_id: Option<&str>,
    ) -> PyResult<Option<NativeRoleMeta>> {
        py.without_gil(|| result(self.registry.get_role_meta(role_name, instance_id)))
            .map(|value| value.map(|value| NativeRoleMeta { value }))
    }
    fn get_roles_by_name(&self, py: Python<'_>, role_name: &str) -> PyResult<Py<PyAny>> {
        metadata_map(
            py,
            py.without_gil(|| result(self.registry.get_roles_by_name(role_name)))?,
        )
    }
    fn get_all_roles(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        metadata_inventory(
            py,
            py.without_gil(|| result(self.registry.get_all_roles()))?,
        )
    }
    fn get_all_roles_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let registry=self.registry.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {registry.get_all_roles_async().await},
            |values,py|metadata_inventory(py,values),|error|result::<()>(Err(error)).unwrap_err(),||Ok(()))
    }
    #[pyo3(signature=(event_loop, port, namespace, parameter, revision, schema, component, sequence_hash_ids, page_tokens, target_roles, top_k=None, timeout_ms=None, macro_page_tokens=None, session_id=None, session_routing_enabled=false))]
    #[allow(clippy::too_many_arguments)]
    fn query_cache_affinity_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
        namespace: String,
        parameter: String,
        revision: String,
        schema: String,
        component: String,
        sequence_hash_ids: Vec<i128>,
        page_tokens: usize,
        target_roles: Vec<String>,
        top_k: Option<usize>,
        timeout_ms: Option<u64>,
        macro_page_tokens: Option<usize>,
        session_id: Option<String>,
        session_routing_enabled: bool,
    ) -> PyResult<Py<PyAny>> {
        let registry = self.registry.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move {
                registry
                    .query_cache_affinity_async(
                        &namespace,
                        &parameter,
                        &revision,
                        &schema,
                        &component,
                        &sequence_hash_ids,
                        page_tokens,
                        &target_roles,
                        top_k,
                        timeout_ms,
                        macro_page_tokens,
                        session_id.as_deref(),
                        session_routing_enabled,
                        None,
                    )
                    .await
            },
            |res, py| {
                let value = serde_json::to_value(res)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                crate::python_payload::to_py(py, &value)
            },
            |error| result::<()>(Err(error)).unwrap_err(),
            || Ok(()),
        )
    }
    fn get_all_ttl_alive_roles(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        metadata_inventory(
            py,
            py.without_gil(|| result(self.registry.get_all_ttl_alive_roles()))?,
        )
    }
    #[pyo3(signature=(role_name, instance_id=None))]
    fn get_role_address(
        &self,
        py: Python<'_>,
        role_name: &str,
        instance_id: Option<&str>,
    ) -> PyResult<Option<String>> {
        py.without_gil(|| result(self.registry.get_role_address(role_name, instance_id)))
    }
    fn get_roles_addresses(&self, py: Python<'_>, role_name: &str) -> PyResult<Py<PyAny>> {
        let values = py.without_gil(|| result(self.registry.get_roles_addresses(role_name)))?;
        let out = PyDict::new(py);
        for (key, value) in values {
            out.set_item(key, value)?;
        }
        Ok(out.unbind().into_any())
    }
    fn scheduling_config(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let cfg = py.without_gil(|| self.registry.scheduling_config());
        let value = serde_json::to_value(cfg).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }
    fn heartbeat(&self, py: Python<'_>) -> PyResult<()> {
        py.without_gil(|| result(self.registry.heartbeat()))
    }
    fn refresh_role_cache(&self, py: Python<'_>) -> PyResult<()> {
        py.without_gil(|| result(self.registry.refresh_role_cache()))
    }
    fn set_status(&self, py: Python<'_>, status: &str) -> PyResult<()> {
        py.without_gil(|| result(self.registry.set_status(status)))
    }
    fn compare_and_set_status(
        &self,
        py: Python<'_>,
        expected: &str,
        new_status: &str,
    ) -> PyResult<bool> {
        py.without_gil(|| result(self.registry.compare_and_set_status(expected, new_status)))
    }
    fn enable_liveness_watchdog(&self, timeout_s: f64) -> PyResult<()> {
        result(self.registry.enable_liveness_watchdog(timeout_s))
    }
    fn disable_liveness_watchdog(&self) {
        self.registry.disable_liveness_watchdog()
    }
    fn touch_liveness(&self) {
        self.registry.touch_liveness()
    }
    fn set_dp_size(&self, py: Python<'_>, dp_size: i64) -> PyResult<()> {
        py.without_gil(|| result(self.registry.set_dp_size(dp_size)))
    }
    #[pyo3(signature=(session_id,gc_id,ttl=86400))]
    fn register_cancel_graph_call(
        &self,
        py: Python<'_>,
        session_id: &str,
        gc_id: &str,
        ttl: i64,
    ) -> PyResult<()> {
        py.without_gil(|| {
            result(
                self.registry
                    .register_cancel_graph_call(session_id, gc_id, ttl),
            )
        })
    }
    #[pyo3(signature=(event_loop,port,session_id,gc_id,ttl=86400))]
    fn register_cancel_graph_call_async(
        &self, py: Python<'_>, event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
        session_id: String, gc_id: String, ttl: i64,
    ) -> PyResult<Py<PyAny>> {
        let registry = self.registry.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {registry.register_cancel_graph_call_async(&session_id,&gc_id,ttl).await},
            |(),py|Ok(py.None()), |failure|result::<()>(Err(failure)).unwrap_err(), ||Ok(()))
    }
    fn remove_cancel_graph_call_async(
        &self, py: Python<'_>, event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
        session_id: String, gc_id: String,
    ) -> PyResult<Py<PyAny>> {
        let registry = self.registry.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {registry.remove_cancel_graph_call_async(&session_id,&gc_id).await},
            |(),py|Ok(py.None()), |failure|result::<()>(Err(failure)).unwrap_err(), ||Ok(()))
    }
    #[pyo3(signature=(session_id,gc_id=None))]
    fn get_cancel_graph_calls(
        &self,
        py: Python<'_>,
        session_id: &str,
        gc_id: Option<&str>,
    ) -> PyResult<Vec<String>> {
        py.without_gil(|| result(self.registry.get_cancel_graph_calls(session_id, gc_id)))
    }
    #[pyo3(signature=(event_loop,port,session_id,gc_id=None))]
    fn get_resident_cancel_interfaces_async(&self,py:Python<'_>,event_loop:Py<PyAny>,
        port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        session_id:String,gc_id:Option<String>)->PyResult<Py<PyAny>> {
        let registry=self.registry.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {registry.get_resident_cancel_interfaces_async(&session_id,gc_id.as_deref()).await},
            |rows,py|to_python(py,&value(rows)?), |failure|result::<()>(Err(failure)).unwrap_err(), ||Ok(()))
    }
    fn retain_cancel_interface_async(&self,py:Python<'_>,session_id:String,gc_id:String,interface:String,ttl:i64,
        event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let registry=self.registry.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {registry.retain_cancel_interface_async(&session_id,&gc_id,&interface,ttl).await},
            |cancelled,py|Ok(cancelled.into_pyobject(py)?.to_owned().into_any().unbind()), |failure|result::<()>(Err(failure)).unwrap_err(), ||Ok(()))
    }
    #[pyo3(signature=(session_id,gc_id,interface,route_path,ttl=86400))]
    fn register_cancel_interface(
        &self,
        py: Python<'_>,
        session_id: &str,
        gc_id: &str,
        interface: &str,
        route_path: &str,
        ttl: i64,
    ) -> PyResult<bool> {
        py.without_gil(|| {
            result(
                self.registry
                    .register_cancel_interface(session_id, gc_id, interface, route_path, ttl),
            )
        })
    }
    #[pyo3(signature=(session_id,gc_ids,ttl=300))]
    fn mark_cancelled_graph_calls(
        &self,
        py: Python<'_>,
        session_id: &str,
        gc_ids: Vec<String>,
        ttl: i64,
    ) -> PyResult<()> {
        py.without_gil(|| {
            result(
                self.registry
                    .mark_cancelled_graph_calls(session_id, &gc_ids, ttl),
            )
        })
    }
    #[pyo3(signature=(session_id,gc_id,ttl=300))]
    fn mark_cancelled_graph_call(
        &self,
        py: Python<'_>,
        session_id: &str,
        gc_id: &str,
        ttl: i64,
    ) -> PyResult<()> {
        py.without_gil(|| {
            result(
                self.registry
                    .mark_cancelled_graph_call(session_id, gc_id, ttl),
            )
        })
    }
    fn is_cancelled_graph_call(
        &self,
        py: Python<'_>,
        session_id: &str,
        gc_id: &str,
    ) -> PyResult<bool> {
        py.without_gil(|| result(self.registry.is_cancelled_graph_call(session_id, gc_id)))
    }
    fn remove_cancel_graph_call(
        &self,
        py: Python<'_>,
        session_id: &str,
        gc_id: &str,
    ) -> PyResult<()> {
        py.without_gil(|| result(self.registry.remove_cancel_graph_call(session_id, gc_id)))
    }
    #[pyo3(signature=(role_name="memory_manager"))]
    fn get_memory_manager_addresses(
        &self,
        py: Python<'_>,
        role_name: &str,
    ) -> PyResult<Vec<(String, i64)>> {
        py.without_gil(|| result(self.registry.get_memory_manager_addresses(role_name)))
    }
    fn get_all_active_memory_manager_addresses(
        &self,
        py: Python<'_>,
    ) -> PyResult<Vec<(String, i64)>> {
        py.without_gil(|| result(self.registry.get_all_active_memory_manager_addresses()))
    }
    #[pyo3(signature=(role_name="memory_manager"))]
    fn get_all_memory_manager_addresses(
        &self,
        py: Python<'_>,
        role_name: &str,
    ) -> Vec<(String, i64)> {
        py.without_gil(|| self.registry.get_all_memory_manager_addresses(role_name))
    }
    #[pyo3(signature=(ip,port,role_name="memory_manager"))]
    fn remove_all_memory_manager_address(
        &self,
        py: Python<'_>,
        ip: &str,
        port: i64,
        role_name: &str,
    ) -> bool {
        py.without_gil(|| {
            self.registry
                .remove_all_memory_manager_address(ip, port, role_name)
        })
    }
    fn batch_get_mm_info(
        &self,
        py: Python<'_>,
        ip_port_list: Vec<(String, i64)>,
    ) -> PyResult<Py<PyAny>> {
        let values = py.without_gil(|| result(self.registry.batch_get_mm_info(&ip_port_list)))?;
        let out = PyDict::new(py);
        for (key, value) in values {
            out.set_item(key, value)?;
        }
        Ok(out.unbind().into_any())
    }
    fn batch_get_mm_info_async(
        &self, py: Python<'_>, event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
        ip_port_list: Vec<(String, i64)>,
    ) -> PyResult<Py<PyAny>> {
        let registry = self.registry.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py, event_loop, port,
            async move { registry.batch_get_mm_info_async(&ip_port_list).await },
            |values, py| {
                let out = PyDict::new(py);
                for (key, value) in values { out.set_item(key, value)?; }
                Ok(out.unbind().into_any())
            }, |error| result::<()>(Err(error)).unwrap_err(), || Ok(()))
    }
    fn set_kv(&self, py: Python<'_>, key: &str, value: &str, ttl: i64) -> bool {
        py.without_gil(|| self.registry.set_kv(key, value, ttl))
    }
    fn get_kv(&self, py: Python<'_>, key: &str) -> Option<String> {
        py.without_gil(|| self.registry.get_kv(key))
    }
    fn batch_get_kv(&self, py: Python<'_>, keys: Vec<String>) -> PyResult<Py<PyAny>> {
        let values = py.without_gil(|| self.registry.batch_get_kv(&keys));
        let out = PyDict::new(py);
        for (key, value) in values {
            out.set_item(key, value)?;
        }
        Ok(out.unbind().into_any())
    }
    fn delete_kv(&self, py: Python<'_>, key: &str) -> bool {
        py.without_gil(|| self.registry.delete_kv(key))
    }
    fn batch_delete_kv(&self, py: Python<'_>, keys: Vec<String>) -> PyResult<Py<PyAny>> {
        let values = py.without_gil(|| self.registry.batch_delete_kv(&keys));
        let out = PyDict::new(py);
        for (key, value) in values {
            out.set_item(key, value)?;
        }
        Ok(out.unbind().into_any())
    }
    #[pyo3(signature=(prefix,count=200))]
    fn scan_kv_by_prefix(&self, py: Python<'_>, prefix: &str, count: usize) -> Vec<String> {
        py.without_gil(|| self.registry.scan_kv_by_prefix(prefix, count))
    }
    #[pyo3(signature=(prefix,count=200))]
    fn get_kv_by_prefix(&self, py: Python<'_>, prefix: &str, count: usize) -> PyResult<Py<PyAny>> {
        let values = py.without_gil(|| self.registry.get_kv_by_prefix(prefix, count));
        let out = PyDict::new(py);
        for (key, value) in values {
            out.set_item(key, value)?;
        }
        Ok(out.unbind().into_any())
    }
    fn list_len(&self, py: Python<'_>, key: &str) -> Option<u64> {
        py.without_gil(|| self.registry.list_len(key))
    }
    fn redis_pool_capacity(&self, py: Python<'_>) -> usize {
        py.without_gil(|| self.registry.redis_pool_capacity())
    }
    fn role_key_ttl(&self, py: Python<'_>) -> i64 {
        py.without_gil(|| self.registry.role_key_ttl())
    }
    fn healthy_timeout(&self, py: Python<'_>) -> f64 {
        py.without_gil(|| self.registry.healthy_timeout())
    }
    fn last_background_error(&self, py: Python<'_>) -> Option<String> {
        py.without_gil(|| self.registry.last_background_error())
    }
    #[pyo3(signature=(session_id,gc_id=None))]
    fn get_cancel_interfaces(
        &self,
        py: Python<'_>,
        session_id: &str,
        gc_id: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        to_python(
            py,
            &value(py.without_gil(|| {
                result(self.registry.get_cancel_interfaces(session_id, gc_id))
            })?)?,
        )
    }
    fn list_append(
        &self,
        py: Python<'_>,
        key: &str,
        value: &Bound<'_, PyAny>,
        ttl: i64,
    ) -> PyResult<bool> {
        let value = crate::python_sdk_registry::typed_element(py, value)?;
        Ok(py.without_gil(|| self.registry.list_append(key, &value, ttl)))
    }
    fn list_set(
        &self,
        py: Python<'_>,
        key: &str,
        values: &Bound<'_, PyAny>,
        ttl: i64,
    ) -> PyResult<bool> {
        let values = values
            .try_iter()?
            .map(|v| crate::python_sdk_registry::typed_element(py, &v?))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(py.without_gil(|| self.registry.list_set(key, &values, ttl)))
    }
    #[pyo3(signature=(key,start=0,end=-1,value_type=None))]
    fn list_get(
        &self,
        py: Python<'_>,
        key: &str,
        start: i64,
        end: i64,
        value_type: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let kind = python_list_type(py, value_type)?;
        let values = py.without_gil(|| self.registry.list_get(key, start, end, kind));
        crate::python_sdk_registry::elements_to_python(py, values)
    }
    #[pyo3(signature=(keys,start=0,end=-1,value_type=None))]
    fn batch_list_get(
        &self,
        py: Python<'_>,
        keys: Vec<String>,
        start: i64,
        end: i64,
        value_type: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let kind = python_list_type(py, value_type)?;
        let values = py.without_gil(|| self.registry.batch_list_get(&keys, start, end, kind));
        let output = PyDict::new(py);
        for (key, values) in values {
            output.set_item(
                key,
                crate::python_sdk_registry::elements_to_python(py, values)?,
            )?;
        }
        Ok(output.unbind().into_any())
    }
    #[pyo3(signature=(session_id,role_interface_strategy_and_count_map,session_role_level_only=true,request_meta=None,*,request_key=None,save_decision=true))]
    fn get_route_path(
        &self,
        py: Python<'_>,
        session_id: &str,
        role_interface_strategy_and_count_map: &Bound<'_, PyAny>,
        session_role_level_only: bool,
        request_meta: Option<&Bound<'_, PyAny>>,
        request_key: Option<PyRef<'_, PythonRequestKey>>,
        save_decision: bool,
    ) -> PyResult<Py<PyAny>> {
        self.routes(
            py,
            session_id,
            role_interface_strategy_and_count_map,
            session_role_level_only,
            request_meta,
            request_key,
            false,
            false,
            save_decision,
        )
    }
    #[pyo3(signature=(session_id,role_interface_strategy_and_count_map,session_role_level_only=true,request_meta=None,*,request_key=None,fresh=true,save_decision=true))]
    fn get_route_candidates(
        &self,
        py: Python<'_>,
        session_id: &str,
        role_interface_strategy_and_count_map: &Bound<'_, PyAny>,
        session_role_level_only: bool,
        request_meta: Option<&Bound<'_, PyAny>>,
        request_key: Option<PyRef<'_, PythonRequestKey>>,
        fresh: bool,
        save_decision: bool,
    ) -> PyResult<Py<PyAny>> {
        self.routes(
            py,
            session_id,
            role_interface_strategy_and_count_map,
            session_role_level_only,
            request_meta,
            request_key,
            true,
            fresh,
            save_decision,
        )
    }
    #[pyo3(signature=(event_loop,port,session_id,role_interface_strategy_and_count_map,session_role_level_only=true,request_meta=None,*,request_key=None,fresh=true,save_decision=true))]
    fn get_route_candidates_async(
        &self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        session_id:String,role_interface_strategy_and_count_map:&Bound<'_,PyAny>,
        session_role_level_only:bool,request_meta:Option<&Bound<'_,PyAny>>,
        request_key:Option<PyRef<'_,PythonRequestKey>>,fresh:bool,save_decision:bool,
    )->PyResult<Py<PyAny>> {
        let args=PyDict::new(py);args.set_item("session_id",&session_id)?;
        args.set_item("role_interface_strategy_and_count_map",role_interface_strategy_and_count_map)?;
        if let Some(meta)=request_meta {args.set_item("request_meta",meta)?;}
        let (args,strings)=crate::python_sdk_registry::route_object_arguments(py,&args)?;
        let requests:RouteRequests=field(&args,"role_interface_strategy_and_count_map")?;
        let request_meta_val = request_meta.map(from_python::<Value>).transpose()?;
        let key=request_key.map(|key|key.request.clone());let registry=self.registry.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {
                registry
                    .select_routes_with_values_commit_async(
                        &session_id,
                        &requests,
                        session_role_level_only,
                        request_meta_val.as_ref(),
                        key.as_ref(),
                        fresh,
                        Some(&strings),
                        save_decision,
                    )
                    .await
            },
            move |selection, py| {
                let routes = routes_to_python(py, selection.paths, selection.candidates, true)?;
                if save_decision {
                    Ok(routes)
                } else {
                    Ok(Py::new(
                        py,
                        NativeRouteDecision {
                            routes,
                            pending_commit: selection.pending_commit,
                        },
                    )?
                    .into_any())
                }
            },
            |error|result::<()>(Err(error)).unwrap_err(),||Ok(()))
    }
    fn start(&self, py: Python<'_>) -> PyResult<()> {
        py.without_gil(|| result(self.registry.start()))
    }
    fn is_running(&self) -> bool {
        self.registry.is_running()
    }
    fn stop(&self, py: Python<'_>) -> PyResult<()> {
        py.without_gil(|| result(self.registry.stop()))
    }
}

impl NativeServiceRegistry {
    fn routes(
        &self,
        py: Python<'_>,
        session: &str,
        specs: &Bound<'_, PyAny>,
        level: bool,
        meta: Option<&Bound<'_, PyAny>>,
        key: Option<PyRef<'_, PythonRequestKey>>,
        structured: bool,
        fresh: bool,
        save_decision: bool,
    ) -> PyResult<Py<PyAny>> {
        let args = PyDict::new(py);
        args.set_item("session_id", session)?;
        args.set_item("role_interface_strategy_and_count_map", specs)?;
        if let Some(meta) = meta {
            args.set_item("request_meta", meta)?;
        }
        let (args, strings) = crate::python_sdk_registry::route_object_arguments(py, &args)?;
        let requests: RouteRequests = field(&args, "role_interface_strategy_and_count_map")?;
        let request_meta_val = meta
            .map(from_python::<Value>)
            .transpose()?;
        let key = key.map(|key| key.request.clone());
        let selection = py.without_gil(|| {
            result(self.registry.select_routes_with_values_commit(
                session,
                &requests,
                level,
                request_meta_val.as_ref(),
                key.as_ref(),
                fresh,
                Some(&strings),
                save_decision,
            ))
        })?;
        let routes = routes_to_python(py, selection.paths, selection.candidates, structured)?;
        if save_decision {
            Ok(routes)
        } else {
            Ok(Py::new(
                py,
                NativeRouteDecision {
                    routes,
                    pending_commit: selection.pending_commit,
                },
            )?
            .into_any())
        }
    }
}

fn metadata_map(
    py: Python<'_>,
    values: IndexMap<String, crate::discovery::utils::RoleMeta>,
) -> PyResult<Py<PyAny>> {
    let out = PyDict::new(py);
    for (key, value) in values {
        out.set_item(key, Py::new(py, NativeRoleMeta { value })?)?;
    }
    Ok(out.unbind().into_any())
}
fn metadata_inventory(
    py: Python<'_>,
    values: crate::discovery::registry::RoleInventory,
) -> PyResult<Py<PyAny>> {
    let out = PyDict::new(py);
    for (key, value) in values {
        out.set_item(key, metadata_map(py, value)?)?;
    }
    Ok(out.unbind().into_any())
}
fn python_list_type(py: Python<'_>, value: Option<&Bound<'_, PyAny>>) -> PyResult<ListValueType> {
    let Some(value) = value else {
        return Ok(ListValueType::String);
    };
    if value.is(&py.get_type::<pyo3::types::PyInt>()) {
        Ok(ListValueType::Integer)
    } else if value.is(&py.get_type::<pyo3::types::PyFloat>()) {
        Ok(ListValueType::Float)
    } else {
        Ok(ListValueType::String)
    }
}
#[pyclass(name = "ResourceOperations", module = "omni_flow.control_flow._native")]
pub struct NativeResourceOperations {
    ops: crate::discovery::resource_operations::ResourceOperations,
}

#[pymethods]
impl NativeResourceOperations {
    #[new]
    #[pyo3(signature=(redis_connection, deployment_id, resource_group, service_version=None))]
    fn new(
        redis_connection: String,
        deployment_id: String,
        resource_group: String,
        service_version: Option<u64>,
    ) -> PyResult<Self> {
        let scope = crate::discovery::resource_operations::ResourceScope {
            deployment_id,
            resource_group,
        };
        let resolved_version = match service_version {
            Some(v) => Some(v),
            None => crate::discovery::version::KeySpace::from_env()
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .service_version(),
        };
        let ops = crate::discovery::resource_operations::ResourceOperations::connect_for_version(
            &redis_connection,
            scope,
            resolved_version,
        )
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { ops })
    }

    #[pyo3(signature=(members, extra_templates=None))]
    fn register_members(
        &self,
        py: Python<'_>,
        members: &Bound<'_, PyAny>,
        extra_templates: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let parsed: Vec<crate::discovery::resource_operations::ManagedInstance> =
            crate::python_protocol::from_python(members)?;
        let templates: std::collections::BTreeMap<
            String,
            crate::discovery::resource_operations::PlacementTemplate,
        > = match extra_templates {
            Some(raw) if !raw.is_none() => crate::python_protocol::from_python(raw)?,
            _ => std::collections::BTreeMap::new(),
        };
        let inv = py
            .without_gil(|| {
                crate::support::task::block_on(
                    self.ops.register_members_with_templates(parsed, templates),
                )
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let value = serde_json::to_value(inv)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }

    #[pyo3(signature=(members, extra_templates=None))]
    fn reconcile_inventory(
        &self,
        py: Python<'_>,
        members: &Bound<'_, PyAny>,
        extra_templates: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let parsed: Vec<crate::discovery::resource_operations::ManagedInstance> =
            crate::python_protocol::from_python(members)?;
        let templates: std::collections::BTreeMap<
            String,
            crate::discovery::resource_operations::PlacementTemplate,
        > = match extra_templates {
            Some(raw) if !raw.is_none() => crate::python_protocol::from_python(raw)?,
            _ => std::collections::BTreeMap::new(),
        };
        let inv = py
            .without_gil(|| {
                crate::support::task::block_on(self.ops.reconcile_inventory(parsed, templates))
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let value = serde_json::to_value(inv)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }

    fn submit(&self, py: Python<'_>, operation_id: String, plan: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let parsed: crate::discovery::resource_plan::ResourcePlan =
            crate::python_protocol::from_python(plan)?;
        let op = py
            .without_gil(|| crate::support::task::block_on(self.ops.submit(&operation_id, parsed)))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let value = serde_json::to_value(op)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }

    fn inventory(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let inv = py
            .without_gil(|| crate::support::task::block_on(self.ops.inventory()))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let value = serde_json::to_value(inv)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }

    fn active(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let active = py
            .without_gil(|| crate::support::task::block_on(self.ops.active()))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let value = serde_json::to_value(active)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }

    fn drain_acknowledged(&self, py: Python<'_>, command: &Bound<'_, PyAny>) -> PyResult<bool> {
        let cmd: crate::discovery::resource_operations::DrainCommand =
            crate::python_protocol::from_python(command)?;
        py.without_gil(|| crate::support::task::block_on(self.ops.drain_acknowledged(&cmd)))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn complete(&self, py: Python<'_>, operation_id: String, completion: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let parsed: crate::discovery::resource_operations::ResourceCompletion =
            crate::python_protocol::from_python(completion)?;
        let next = py
            .without_gil(|| crate::support::task::block_on(self.ops.complete(&operation_id, &parsed)))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let value = serde_json::to_value(next)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }

    #[pyo3(signature=(operation_id, message, keep_reserved=false))]
    fn record_failure(
        &self,
        py: Python<'_>,
        operation_id: String,
        message: String,
        keep_reserved: bool,
    ) -> PyResult<()> {
        py.without_gil(|| {
            crate::support::task::block_on(
                self.ops
                    .record_failure_with_options(&operation_id, &message, keep_reserved),
            )
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn set_operation_phase(
        &self,
        py: Python<'_>,
        operation_id: String,
        phase: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let parsed: serde_json::Value = crate::python_protocol::from_python(phase)?;
        py.without_gil(|| {
            crate::support::task::block_on(self.ops.set_operation_phase(&operation_id, &parsed))
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn operation_control(&self, py: Python<'_>, operation_id: String) -> PyResult<Py<PyAny>> {
        let control = py
            .without_gil(|| crate::support::task::block_on(self.ops.operation_control(&operation_id)))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        match control {
            Some(val) => crate::python_payload::to_py(py, &val),
            None => Ok(py.None()),
        }
    }
}

#[pyclass(name = "ResourceReceiver", module = "omni_flow.control_flow._native")]
pub struct NativeResourceReceiver {
    receiver: crate::discovery::resource_receiver::ResourceReceiver,
}

#[pymethods]
impl NativeResourceReceiver {
    #[staticmethod]
    fn start(
        registry: &NativeServiceRegistry,
        admission: &crate::python_roles::PythonRoleAdmission,
        placement: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let placement: crate::discovery::resource_receiver::RolePlacement =
            crate::python_protocol::from_python(placement)?;
        let binding =
            crate::discovery::resource_receiver::ResourceControlBinding::from_placement(placement)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let receiver = crate::discovery::resource_receiver::ResourceReceiver::start(
            registry.registry(),
            admission.admission.clone(),
            binding,
        )
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { receiver })
    }

    fn descriptor(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value = serde_json::to_value(self.receiver.descriptor())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }

    fn status(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value = serde_json::to_value(self.receiver.status())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        py.without_gil(|| crate::support::task::block_on(self.receiver.close()));
        Ok(())
    }
}

#[pyclass(name = "ClusterScheduler", module = "omni_flow.control_flow._native")]
pub struct NativeClusterScheduler {
    scheduler: crate::discovery::cluster_scheduler::ClusterScheduler,
}

#[pymethods]
impl NativeClusterScheduler {
    #[new]
    #[pyo3(signature=(redis_connection, namespace="default"))]
    fn new(redis_connection: String, namespace: &str) -> PyResult<Self> {
        let scheduler =
            crate::discovery::cluster_scheduler::ClusterScheduler::connect(&redis_connection, namespace)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { scheduler })
    }

    #[pyo3(signature=(candidate_id, lease_ttl_ms, min_epoch=0))]
    fn try_acquire_or_renew_leader(
        &self,
        py: Python<'_>,
        candidate_id: String,
        lease_ttl_ms: u64,
        min_epoch: u64,
    ) -> PyResult<Py<PyAny>> {
        let lease = py
            .without_gil(|| {
                crate::support::task::block_on(
                    self.scheduler
                        .try_acquire_or_renew_leader_with_floor(
                            &candidate_id,
                            lease_ttl_ms,
                            min_epoch,
                        ),
                )
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let value = serde_json::to_value(lease).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }

    fn current_leader(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let lease = py
            .without_gil(|| crate::support::task::block_on(self.scheduler.current_leader()))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let value = serde_json::to_value(lease).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }

    fn heartbeat_node(&self, py: Python<'_>, node: &Bound<'_, PyAny>, ttl_seconds: u64) -> PyResult<()> {
        let parsed: crate::discovery::cluster_scheduler::NodeDescriptor =
            crate::python_protocol::from_python(node)?;
        py.without_gil(|| {
            crate::support::task::block_on(self.scheduler.heartbeat_node(&parsed, ttl_seconds))
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn live_nodes(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let nodes = py
            .without_gil(|| crate::support::task::block_on(self.scheduler.live_nodes()))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let value = serde_json::to_value(nodes).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }

    fn list_allocations(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let allocs = py
            .without_gil(|| crate::support::task::block_on(self.scheduler.list_allocations()))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let value = serde_json::to_value(allocs).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }

    fn plan_gang_allocation(
        &self,
        py: Python<'_>,
        request: &Bound<'_, PyAny>,
        nodes: &Bound<'_, PyAny>,
        occupied_devices: &Bound<'_, PyAny>,
        occupied_cpu: &Bound<'_, PyAny>,
        epoch: u64,
    ) -> PyResult<Py<PyAny>> {
        let req: crate::discovery::cluster_scheduler::GangRequest =
            crate::python_protocol::from_python(request)?;
        let nodes: Vec<crate::discovery::cluster_scheduler::NodeDescriptor> =
            crate::python_protocol::from_python(nodes)?;
        let occ_dev: std::collections::BTreeMap<String, std::collections::BTreeSet<u32>> =
            crate::python_protocol::from_python(occupied_devices)?;
        let occ_cpu: std::collections::BTreeMap<String, u64> =
            crate::python_protocol::from_python(occupied_cpu)?;
        let plan = py
            .without_gil(|| {
                crate::discovery::cluster_scheduler::plan_gang_allocation(
                    &req, &nodes, &occ_dev, &occ_cpu, epoch,
                )
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let value = serde_json::to_value(plan).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }

    fn commit_gang_allocation(
        &self,
        py: Python<'_>,
        leader_id: String,
        allocation: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let alloc: crate::discovery::cluster_scheduler::GangAllocation =
            crate::python_protocol::from_python(allocation)?;
        py.without_gil(|| {
            crate::support::task::block_on(self.scheduler.commit_gang_allocation(&leader_id, &alloc))
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn attach_member(
        &self,
        py: Python<'_>,
        leader_id: String,
        epoch: u64,
        allocation_id: String,
        member_id: String,
    ) -> PyResult<()> {
        py.without_gil(|| {
            crate::support::task::block_on(self.scheduler.attach_member(
                &leader_id,
                epoch,
                &allocation_id,
                &member_id,
            ))
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    #[pyo3(signature=(leader_id, epoch, allocation_id, member_id, release_if_empty=true))]
    fn detach_member(
        &self,
        py: Python<'_>,
        leader_id: String,
        epoch: u64,
        allocation_id: String,
        member_id: String,
        release_if_empty: bool,
    ) -> PyResult<usize> {
        py.without_gil(|| {
            crate::support::task::block_on(self.scheduler.detach_member(
                &leader_id,
                epoch,
                &allocation_id,
                &member_id,
                release_if_empty,
            ))
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    #[pyo3(signature=(leader_id, epoch, allocation_id, force=true))]
    fn release_gang_allocation(
        &self,
        py: Python<'_>,
        leader_id: String,
        epoch: u64,
        allocation_id: String,
        force: bool,
    ) -> PyResult<()> {
        py.without_gil(|| {
            crate::support::task::block_on(self.scheduler.release_gang_allocation_checked(
                &leader_id,
                epoch,
                &allocation_id,
                force,
            ))
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn dispatch_command(
        &self,
        py: Python<'_>,
        leader_id: String,
        epoch: u64,
        node_id: String,
        command: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let cmd: crate::discovery::cluster_scheduler::NodeCommand =
            crate::python_protocol::from_python(command)?;
        py.without_gil(|| {
            crate::support::task::block_on(
                self.scheduler
                    .dispatch_command(&leader_id, epoch, &node_id, &cmd),
            )
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn pop_command(&self, py: Python<'_>, node_id: String) -> PyResult<Py<PyAny>> {
        let cmd = py
            .without_gil(|| crate::support::task::block_on(self.scheduler.pop_command(&node_id)))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let value = serde_json::to_value(cmd).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }

    fn publish_receipt(&self, py: Python<'_>, receipt: &Bound<'_, PyAny>) -> PyResult<()> {
        let rec: crate::discovery::cluster_scheduler::CommandReceipt =
            crate::python_protocol::from_python(receipt)?;
        py.without_gil(|| crate::support::task::block_on(self.scheduler.publish_receipt(&rec)))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn get_receipt(&self, py: Python<'_>, command_id: String) -> PyResult<Py<PyAny>> {
        let rec = py
            .without_gil(|| crate::support::task::block_on(self.scheduler.get_receipt(&command_id)))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let value = serde_json::to_value(rec).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }

    fn report_node_processes(
        &self,
        py: Python<'_>,
        node_id: String,
        records: &Bound<'_, PyAny>,
        ttl_seconds: u64,
    ) -> PyResult<()> {
        let parsed: Vec<crate::discovery::cluster_scheduler::ProcessStatusRecord> =
            crate::python_protocol::from_python(records)?;
        py.without_gil(|| {
            crate::support::task::block_on(
                self.scheduler
                    .report_node_processes(&node_id, &parsed, ttl_seconds),
            )
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn get_node_processes(&self, py: Python<'_>, node_id: String) -> PyResult<Py<PyAny>> {
        let recs = py
            .without_gil(|| {
                crate::support::task::block_on(self.scheduler.get_node_processes(&node_id))
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let value =
            serde_json::to_value(recs).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }

    fn sync_degraded_allocations(
        &self,
        py: Python<'_>,
        leader_id: String,
        epoch: u64,
        now_ts: u64,
        grace_seconds: u64,
    ) -> PyResult<Py<PyAny>> {
        let degraded = py
            .without_gil(|| {
                crate::support::task::block_on(self.scheduler.sync_degraded_allocations(
                    &leader_id,
                    epoch,
                    now_ts,
                    grace_seconds,
                ))
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let value =
            serde_json::to_value(degraded).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }

    fn force_evict_degraded_allocation(
        &self,
        py: Python<'_>,
        leader_id: String,
        epoch: u64,
        allocation_id: String,
    ) -> PyResult<()> {
        py.without_gil(|| {
            crate::support::task::block_on(self.scheduler.force_evict_degraded_allocation(
                &leader_id,
                epoch,
                &allocation_id,
            ))
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn set_allocation_policy(&self, py: Python<'_>, policy: &Bound<'_, PyAny>) -> PyResult<()> {
        let parsed: crate::discovery::cluster_scheduler::ClusterAllocationPolicy =
            crate::python_protocol::from_python(policy)?;
        py.without_gil(|| {
            crate::support::task::block_on(self.scheduler.set_allocation_policy(&parsed))
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn get_allocation_policy(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let policy = py
            .without_gil(|| crate::support::task::block_on(self.scheduler.get_allocation_policy()))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let value =
            serde_json::to_value(policy).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }

    fn plan_cluster_allocations(
        &self,
        py: Python<'_>,
        policy: &Bound<'_, PyAny>,
        nodes: &Bound<'_, PyAny>,
        existing_allocations: &Bound<'_, PyAny>,
        epoch: u64,
    ) -> PyResult<Py<PyAny>> {
        let policy: crate::discovery::cluster_scheduler::ClusterAllocationPolicy =
            crate::python_protocol::from_python(policy)?;
        let nodes: Vec<crate::discovery::cluster_scheduler::NodeDescriptor> =
            crate::python_protocol::from_python(nodes)?;
        let existing: std::collections::BTreeMap<
            String,
            crate::discovery::cluster_scheduler::GangAllocation,
        > = crate::python_protocol::from_python(existing_allocations)?;
        let plan = py
            .without_gil(|| {
                crate::discovery::cluster_scheduler::plan_cluster_allocations(
                    &policy, &nodes, &existing, epoch,
                )
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let value =
            serde_json::to_value(plan).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }

    #[pyo3(signature=(policy, nodes, existing_allocations, load_states, request, draining_nodes=None))]
    fn plan_cluster_scale_in(
        &self,
        py: Python<'_>,
        policy: &Bound<'_, PyAny>,
        nodes: &Bound<'_, PyAny>,
        existing_allocations: &Bound<'_, PyAny>,
        load_states: &Bound<'_, PyAny>,
        request: &Bound<'_, PyAny>,
        draining_nodes: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let policy: crate::discovery::cluster_scheduler::ClusterAllocationPolicy =
            crate::python_protocol::from_python(policy)?;
        let nodes: Vec<crate::discovery::cluster_scheduler::NodeDescriptor> =
            crate::python_protocol::from_python(nodes)?;
        let existing: std::collections::BTreeMap<
            String,
            crate::discovery::cluster_scheduler::GangAllocation,
        > = crate::python_protocol::from_python(existing_allocations)?;
        let loads: std::collections::BTreeMap<
            String,
            crate::discovery::cluster_scheduler::AllocationLoadState,
        > = crate::python_protocol::from_python(load_states)?;
        let req: crate::discovery::cluster_scheduler::ScaleInRequest =
            crate::python_protocol::from_python(request)?;
        let draining: std::collections::BTreeMap<
            String,
            crate::discovery::cluster_scheduler::NodeDrainNotice,
        > = match draining_nodes {
            Some(raw) if !raw.is_none() => crate::python_protocol::from_python(raw)?,
            _ => std::collections::BTreeMap::new(),
        };
        let plan = py
            .without_gil(|| {
                crate::discovery::cluster_scheduler::plan_cluster_scale_in(
                    &policy, &nodes, &existing, &loads, &draining, &req,
                )
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let value =
            serde_json::to_value(plan).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }

    fn mark_node_draining(&self, py: Python<'_>, notice: &Bound<'_, PyAny>) -> PyResult<()> {
        let parsed: crate::discovery::cluster_scheduler::NodeDrainNotice =
            crate::python_protocol::from_python(notice)?;
        py.without_gil(|| {
            crate::support::task::block_on(self.scheduler.mark_node_draining(&parsed))
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn clear_node_draining(&self, py: Python<'_>, node_id: String) -> PyResult<()> {
        py.without_gil(|| {
            crate::support::task::block_on(self.scheduler.clear_node_draining(&node_id))
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn list_draining_nodes(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let map = py
            .without_gil(|| crate::support::task::block_on(self.scheduler.list_draining_nodes()))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let value = serde_json::to_value(map).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }

    fn deregister_node(&self, py: Python<'_>, node_id: String) -> PyResult<()> {
        py.without_gil(|| crate::support::task::block_on(self.scheduler.deregister_node(&node_id)))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn set_deletion_costs(
        &self,
        py: Python<'_>,
        leader_id: String,
        epoch: u64,
        costs: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let parsed: std::collections::BTreeMap<String, i32> =
            crate::python_protocol::from_python(costs)?;
        py.without_gil(|| {
            crate::support::task::block_on(self.scheduler.set_deletion_costs(
                &leader_id,
                epoch,
                &parsed,
            ))
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn get_deletion_costs(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let map = py
            .without_gil(|| crate::support::task::block_on(self.scheduler.get_deletion_costs()))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let value = serde_json::to_value(map).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }

    #[pyo3(signature=(now_ts=None))]
    fn cluster_pool_snapshot(&self, py: Python<'_>, now_ts: Option<u64>) -> PyResult<Py<PyAny>> {
        let ts = now_ts.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0)
        });
        let snap = py
            .without_gil(|| {
                crate::support::task::block_on(self.scheduler.cluster_pool_snapshot(ts))
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let value =
            serde_json::to_value(snap).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &value)
    }
}

#[pyclass(name = "VersionRegistry", module = "omni_flow.control_flow._native")]
pub struct NativeVersionRegistry {
    registry: crate::discovery::version::VersionRegistry,
}

#[pymethods]
impl NativeVersionRegistry {
    #[new]
    #[pyo3(signature=(redis_connection, cluster_id="default"))]
    fn new(redis_connection: String, cluster_id: &str) -> PyResult<Self> {
        let registry = crate::discovery::version::VersionRegistry::new(&redis_connection, cluster_id)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { registry })
    }

    #[getter]
    fn cluster_id(&self) -> String {
        self.registry.cluster_id().to_owned()
    }

    fn register_version(&self, py: Python<'_>, spec: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let parsed: crate::discovery::version::VersionRegistrationSpec =
            crate::python_protocol::from_python(spec)?;
        let record = py
            .without_gil(|| self.registry.register_version(&parsed))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let val = serde_json::to_value(record)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &val)
    }

    fn set_resource_scope(
        &self,
        py: Python<'_>,
        version: u64,
        deployment_id: String,
        resource_group: String,
    ) -> PyResult<Py<PyAny>> {
        let scope = crate::discovery::resource_operations::ResourceScope {
            deployment_id,
            resource_group,
        };
        let record = py
            .without_gil(|| self.registry.set_resource_scope(version, &scope))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let val = serde_json::to_value(record)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &val)
    }

    fn get_version(&self, py: Python<'_>, version: u64) -> PyResult<Py<PyAny>> {
        let record = py
            .without_gil(|| self.registry.get_version(version))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let val = serde_json::to_value(record)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &val)
    }

    fn list_versions(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let records = py
            .without_gil(|| self.registry.list_versions())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let val = serde_json::to_value(records)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &val)
    }

    fn latest_registered(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let record = py
            .without_gil(|| self.registry.latest_registered())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let val = serde_json::to_value(record)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &val)
    }

    fn latest_ready(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let record = py
            .without_gil(|| self.registry.latest_ready())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let val = serde_json::to_value(record)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &val)
    }

    fn transition_version(&self, py: Python<'_>, version: u64, state: &str) -> PyResult<Py<PyAny>> {
        let target = match state.trim().to_ascii_lowercase().as_str() {
            "starting" => crate::discovery::version::VersionState::Starting,
            "ready" => crate::discovery::version::VersionState::Ready,
            "draining" | "drain" => crate::discovery::version::VersionState::Draining,
            "retired" | "retire" => crate::discovery::version::VersionState::Retired,
            other => {
                return Err(PyValueError::new_err(format!(
                    "invalid version state: {other:?}"
                )));
            }
        };
        let record = py
            .without_gil(|| self.registry.transition_version(version, target))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let val = serde_json::to_value(record)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &val)
    }

    #[pyo3(signature=(version, healthy_timeout_s=10.0))]
    fn evaluate_readiness(
        &self,
        py: Python<'_>,
        version: u64,
        healthy_timeout_s: f64,
    ) -> PyResult<Py<PyAny>> {
        let readiness = py
            .without_gil(|| self.registry.evaluate_readiness(version, healthy_timeout_s))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let val = serde_json::to_value(readiness)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &val)
    }

    fn active_cache_fingerprints(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let refs = py
            .without_gil(|| self.registry.active_cache_fingerprints())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let val = serde_json::to_value(refs)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &val)
    }

    #[pyo3(signature=(version, purge_orphaned_cache=true))]
    fn purge_retired_version(
        &self,
        py: Python<'_>,
        version: u64,
        purge_orphaned_cache: bool,
    ) -> PyResult<Py<PyAny>> {
        let report = py
            .without_gil(|| self.registry.purge_retired_version(version, purge_orphaned_cache))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let val = serde_json::to_value(report)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &val)
    }

    #[pyo3(signature=(stale_after_secs=600, healthy_timeout_s=10.0, allocated_versions=None, purge_orphaned_cache=true))]
    fn reap_stale_versions(
        &self,
        py: Python<'_>,
        stale_after_secs: u64,
        healthy_timeout_s: f64,
        allocated_versions: Option<Vec<u64>>,
        purge_orphaned_cache: bool,
    ) -> PyResult<Py<PyAny>> {
        let allocs = allocated_versions.unwrap_or_default();
        let reports = py
            .without_gil(|| {
                self.registry.reap_stale_versions(
                    stale_after_secs,
                    healthy_timeout_s,
                    &allocs,
                    purge_orphaned_cache,
                )
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let val = serde_json::to_value(reports)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &val)
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeServiceRegistry>()?;
    module.add_class::<NativeRouteDecision>()?;
    module.add_class::<NativeResourceOperations>()?;
    module.add_class::<NativeResourceReceiver>()?;
    module.add_class::<NativeClusterScheduler>()?;
    module.add_class::<NativeVersionRegistry>()?;
    module.add_class::<omni_redis_connection::python::NativeRedisStartupClient>()?;
    metadata::register(module)
}

fn routes_to_python(py:Python<'_>,paths:crate::discovery::registry::RoutePaths,
    candidates:crate::discovery::registry::RouteCandidates,structured:bool)->PyResult<Py<PyAny>> {
        let out = PyDict::new(py);
        if structured {
            for (role, interfaces) in candidates {
                let inner = PyDict::new(py);
                for (interface, values) in interfaces {
                    let values = values
                        .into_iter()
                        .map(|value| Py::new(py, NativeRoleRouteCandidate { value }))
                        .collect::<PyResult<Vec<_>>>()?;
                    inner.set_item(interface, PyList::new(py, values)?)?;
                }
                out.set_item(role, inner)?;
            }
        } else {
            for (role, interfaces) in paths {
                let inner = PyDict::new(py);
                for (interface, values) in interfaces {
                    inner.set_item(interface, values)?;
                }
                out.set_item(role, inner)?;
            }
        }
        Ok(out.unbind().into_any())
}
