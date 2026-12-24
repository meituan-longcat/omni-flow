//! Python callback boundary only: socket ownership, wire coding, ingress queues,
//! worker scheduling and deadlines remain native.
use omni_native_runtime::bindings::python::PythonBoundary as _;
#[path = "python_transport_values.rs"]
pub(crate) mod values;
use crate::python_roles::PythonRequestKey;
use crate::transport::rpc::{self, Encoding, RpcServer};
use pyo3::{
    exceptions::{PyRuntimeError, PyTimeoutError, PyValueError},
    prelude::*,
};
use std::{
    sync::{Arc, Condvar, Mutex},
    time::Duration,
};
fn error(error: crate::Error) -> PyErr {
    match error {
        crate::Error::RpcTimeout(message) => PyTimeoutError::new_err(message),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}
fn encoding(endpoint: &str) -> Encoding {
    if endpoint.starts_with("ipc://") {
        Encoding::MessagePack
    } else {
        Encoding::Json
    }
}
#[pyclass(
    name = "NativeRpcServer",
    module = "omni_flow.control_flow._native"
)]
pub struct PythonRpcServer {
    servers: Mutex<Vec<RpcServer>>,
    endpoints: Vec<String>,
    binding: Arc<Mutex<RpcBinding>>,
    drained: Condvar,
    deferred: bool,
}
// This snapshot is the sole receiver binding authority. An accepted handler
// clones its native owner before releasing the lock; rebinding cannot redirect
// that physical request or dispose its transport while it is still draining.
struct RpcBinding {
    callback: Option<Arc<Py<PyAny>>>,
    control: Option<Arc<crate::transport::network::NativeTransport>>,
    closing: bool,
    closed: bool,
}
#[pymethods]
impl PythonRpcServer {
    #[new]
    #[pyo3(signature=(endpoints,workers,capacity,callback,deferred=false,control_transport=None))]
    fn new(
        py: Python<'_>,
        endpoints: Vec<String>,
        workers: usize,
        capacity: usize,
        callback: Py<PyAny>,
        deferred: bool,
        control_transport: Option<PyRef<'_, PythonNativeTransport>>,
    ) -> PyResult<Self> {
        if endpoints.is_empty() {
            return Err(PyValueError::new_err("at least one endpoint required"));
        }
        if control_transport.is_some() && !deferred {
            return Err(PyValueError::new_err("native control binding requires deferred RPC dispatch"));
        }
        let binding = Arc::new(Mutex::new(RpcBinding {
            callback: Some(Arc::new(callback)),
            control: control_transport.map(|transport| transport.network.clone()),
            closing: false,
            closed: false,
        }));
        let servers = py
            .without_gil(|| -> crate::Result<Vec<RpcServer>> {
                let mut servers = vec![];
                for endpoint in endpoints {
                    let handler_binding = binding.clone();
                    let direct_binding = binding.clone();
                    let handler = Arc::new(
                        move |path: &str, payload: serde_json::Value, reply: rpc::ReplyHandle| {
                            let (callback, network) = {
                                let binding = handler_binding.lock().unwrap();
                                (binding.callback.clone(), binding.control.clone())
                            };
                            if deferred
                                && (path.starts_with("/_control_flow_")
                                    || matches!(path, "/_omni_flow_" | "/_graph_call_callback_"))
                            {
                                if let Some(network) = network {
                                    // Native bytes, receive policy and reply owner stay
                                    // native. No GIL or Python selector on this path.
                                    let path = path.to_owned();
                                    let ingress=reply.ingress_timestamps();
                                    reply.complete_native_future(async move {
                                        network.receive_owned_observed_async(&path, payload, true,ingress).await
                                    });
                                    return Ok(());
                                }
                            }
                            let callback = callback.ok_or_else(||
                                crate::Error::Runtime("RPC server closed".into()))?;
                            if deferred {
                                omni_native_runtime::bindings::python::with_python(|py| {
                                    let request = crate::python_payload::to_py(py, &payload)?;
                                    let emitter = Py::new(py, PythonRpcReply { reply })?;
                                    callback.call1(py, (path, request, emitter)).map(|_| ())
                                })
                                .map_err(|e| crate::Error::Runtime(e.to_string()))
                            } else {
                                let response = omni_native_runtime::bindings::python::with_python(|py| -> PyResult<_> {
                                    let request = crate::python_payload::to_py(py, &payload)?;
                                    let response = callback.call1(py, (path, request))?;
                                    crate::python_protocol::from_python(response.bind(py))
                                })
                                .map_err(|e| crate::Error::Runtime(e.to_string()))?;
                                reply.complete(response)
                            }
                        },
                    );
                    let direct_handler: Option<rpc::DirectControlHandler> = deferred.then(|| {
                        Arc::new(move |payload: &[u8], reply: &rpc::ReplyHandle, on_decoded: &mut dyn FnMut()| {
                            let network = direct_binding.lock().unwrap().control.clone()?;
                            if network.has_sdk_boundary() {
                                return None;
                            }
                            let direct = rpc::direct_decode::try_decode_msgpack_control_frame(
                                payload,
                                &network.local_endpoint.boot_id,
                            )?;
                            reply.set_progress(direct.progress);
                            on_decoded();
                            let ingress = reply.ingress_timestamps();
                            let envelope = direct.envelope;
                            reply.clone().complete_native_future(async move {
                                network
                                    .receive_decoded_observed_async(envelope, true, ingress)
                                    .await
                            });
                            Some(Ok(()))
                        }) as rpc::DirectControlHandler
                    });
                    servers.push(RpcServer::start_deferred_with_direct(
                        &endpoint,
                        encoding(&endpoint),
                        workers,
                        capacity,
                        handler,
                        direct_handler,
                    )?);
                }
                Ok(servers)
            })
            .map_err(error)?;
        let endpoints = servers
            .iter()
            .map(|server| server.endpoint().to_owned())
            .collect();
        Ok(Self {
            servers: Mutex::new(servers),
            endpoints,
            binding,
            drained: Condvar::new(),
            deferred,
        })
    }
    #[getter]
    fn endpoints(&self) -> Vec<String> {
        self.endpoints.clone()
    }
    /// Explicit registration-time snapshot; never inspect Python per message.
    #[pyo3(signature=(callback,control_transport=None))]
    fn bind_receiver(&self, callback: Py<PyAny>, control_transport: Option<PyRef<'_, PythonNativeTransport>>) -> PyResult<()> {
        if control_transport.is_some() && !self.deferred {
            return Err(PyValueError::new_err("native control binding requires deferred RPC dispatch"));
        }
        let previous = {
            let mut binding = self.binding.lock().unwrap();
            if binding.closing || binding.closed {return Err(PyRuntimeError::new_err("RPC server closed"));}
            let callback = binding.callback.replace(Arc::new(callback));
            let control = std::mem::replace(&mut binding.control,
                control_transport.map(|transport| transport.network.clone()));
            (callback, control)
        };
        // Python/native destructors and reentrant cleanup never run in lock.
        drop(previous);
        Ok(())
    }
    fn close(&self, py: Python<'_>) {
        let owner = {
            let mut binding = self.binding.lock().unwrap();
            if binding.closed {return;}
            if binding.closing {false} else {binding.closing = true; true}
        };
        if !owner {
            py.without_gil(|| {
                let mut binding = self.binding.lock().unwrap();
                while !binding.closed {binding = self.drained.wait(binding).unwrap();}
            });
            return;
        }
        let mut servers = std::mem::take(&mut *self.servers.lock().unwrap());
        py.without_gil(move || {
            for server in &mut servers {
                server.stop();
            }
        });
        let previous = {
            let mut binding = self.binding.lock().unwrap();
            binding.closed = true;
            (binding.callback.take(), binding.control.take())
        };
        self.drained.notify_all();
        drop(previous);
    }
}
// A PyClass may be collected while holding the GIL. Shutdown joins callback
// workers, so release it while draining to avoid blocking their final callback.
impl Drop for PythonRpcServer {
    fn drop(&mut self) {
        let mut servers = std::mem::take(self.servers.get_mut().unwrap());
        if !servers.is_empty() {
            omni_native_runtime::bindings::python::with_python(|py| {
                py.without_gil(move || {
                    for server in &mut servers {
                        server.stop();
                    }
                })
            });
        }
    }
}
#[pyfunction]
#[pyo3(signature=(endpoint,path,payload,timeout_ms=30000))]
fn native_rpc_call(
    py: Python<'_>,
    endpoint: &str,
    path: &str,
    payload: &Bound<'_, PyAny>,
    timeout_ms: u64,
) -> PyResult<Py<PyAny>> {
    let payload = crate::python_protocol::from_python(payload)?;
    let response = py
        .without_gil(|| {
            rpc::request(
                endpoint,
                path,
                payload,
                Duration::from_millis(timeout_ms),
                encoding(endpoint),
            )
        })
        .map_err(error)?;
    crate::python_payload::to_py(py, &response)
}

#[pyfunction]
#[pyo3(signature=(event_loop,port,endpoint,path,payload,timeout_ms=30000))]
fn native_rpc_call_async(
    py: Python<'_>, event_loop: Py<PyAny>,
    port: &omni_native_runtime::bindings::future::NativeCompletionPort,
    endpoint: String, path: String, payload: &Bound<'_, PyAny>, timeout_ms: u64,
) -> PyResult<Py<PyAny>> {
    let payload = crate::python_protocol::from_python(payload)?;
    omni_native_runtime::bindings::future::bound_owned_future_to_python(
        py, event_loop, port,
        async move {
            rpc::request_async(&endpoint, &path, payload, Duration::from_millis(timeout_ms),
                               encoding(&endpoint)).await
        },
        |value, py| crate::python_payload::to_py(py, &value), error, || Ok(()),
    )
}

#[pyfunction]
fn close_native_rpc_clients(py: Python<'_>) {
    py.without_gil(rpc::close_thread_clients);
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonRpcServer>()?;
    module.add_class::<PythonRpcReply>()?;
    module.add_class::<PythonNativeTransport>()?;
    module.add_class::<PythonDeliveryPolicies>()?;
    module.add_function(wrap_pyfunction!(native_rpc_call, module)?)?;
    module.add_function(wrap_pyfunction!(native_rpc_call_async, module)?)?;
    module.add_function(wrap_pyfunction!(close_native_rpc_clients, module)?)?;
    crate::python_public_transport::register(module)?;
    values::register(module)?;
    Ok(())
}

#[pyclass(
    name = "NativeTransport",
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonNativeTransport {
    pub(crate) network: Arc<crate::transport::network::NativeTransport>,
}
#[pymethods]
impl PythonNativeTransport {
    fn configure_delivery(
        &self,
        role: &str,
        config: &Bound<'_, PyAny>,
        global: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let config = crate::python_protocol::from_python(config)?;
        let global = crate::python_protocol::from_python(global)?;
        self.network
            .configure_delivery(role, &config, &global)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
    fn delivery_policy(&self, node: &str) -> f64 {
        let policy = self.network.delivery_policy(node);
        policy.timeout_s
    }

    fn snapshot(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let snapshot = py.without_gil(|| self.network.snapshot());
        crate::python_payload::to_py(py, &snapshot)
    }
    fn configure_backpressure(&self, poll_interval_ms:f64)->PyResult<()> {
        if !poll_interval_ms.is_finite() || poll_interval_ms<=0.0 {
            return Err(PyValueError::new_err("backpressure.poll_interval_ms must be finite and positive"));
        }
        let interval=Duration::try_from_secs_f64(poll_interval_ms/1000.0)
            .map_err(|_|PyValueError::new_err("backpressure interval out of range"))?;
        self.network.set_capacity_poll_interval(interval);
        Ok(())
    }
    fn install_resource_admission(&self,admission:&crate::python_roles::PythonRoleAdmission,
        service:&Bound<'_,pyo3::types::PyCapsule>,graphs:&Bound<'_,PyAny>)->PyResult<()> {
        let recovery_ns=u64::try_from(self.network.capacity_poll_interval().as_nanos())
            .ok().and_then(|ns|ns.checked_mul(4)).filter(|ns|*ns>0)
            .ok_or_else(||PyValueError::new_err("backpressure recovery interval out of range"))?;
        let graphs=crate::python_graph_collection::graph_objects(graphs)?;
        let mut checks=std::collections::BTreeMap::new();
        for (gid,graph) in &graphs {
            for (key,node) in graph.nodes() {
                let bound=crate::graph::collection::bound_global_parameters(&graphs,&node.role)
                    .map_err(|error|PyValueError::new_err(error.to_string()))?;
                checks.insert((gid.clone(),key),bound.admission_checks(node));
            }
        }
        let client=omni_flow_data_flow_v2::sdk::bridge::ClientBridge::new(
            omni_native_runtime::bindings::service_abi::import_capsule(service)?);
        let admission=admission.admission.clone();
        let effects=client.execution_contract();
        self.network.handlers.set_resource_admission_with_contract(Arc::new(move |request,node,graph| {
            let (check_history,check_kv)=checks.get(&(graph,node)).copied().unwrap_or_default();
            let client=client.clone();let admission=admission.clone();
            Box::pin(async move {
                if !check_history && !check_kv {return Ok(());}
                admission.check_data_pressure(&request,||async {
                    match client.call(omni_flow_data_flow_v2::sdk::bridge::ClientCommand::CheckAdmission {check_history,check_kv,tmp_bytes:None,recovery_ns}).await {
                        Ok(_)=>Ok(()),
                        Err(omni_flow_data_flow_v2::DataFlowError::Busy(reason))=>Err(crate::Error::ResourceBusy(reason)),
                        Err(error)=>Err(crate::Error::Runtime(error.to_string())),
                    }
                }).await
            })
        }),effects);
        Ok(())
    }
    fn install_admission(&self, admission: &crate::python_roles::PythonRoleAdmission) {
        let admission = admission.admission.clone();
        self.network
            .handlers
            .set_admission_with_contract(Arc::new(move |request, _node, graph| {
                admission.begin_inbound(request, graph).map(|ticket| {
                    Box::new(RoleAdmissionPermit(ticket))
                        as Box<dyn crate::transport::registry::AdmissionPermit>
                })
            }),omni_native_runtime::service_abi::ExecutionContract::NATIVE);
    }
    fn install_admission_callback(&self, callback: Py<PyAny>,
        dispatcher: &omni_native_runtime::bindings::dispatch::NativeDispatchPort) -> PyResult<()> {
        let callback = Arc::new(callback);
        let sender = dispatcher.sender()?;
        self.network.handlers.set_admission_async(Arc::new(move |request, node, graph| {
            let callback = callback.clone();
            let sender = sender.clone();
            Box::pin(async move {
                sender.call_async(move |py| {
                    callback.call1(py, (PythonRequestKey { request }, node, graph))
                }, |py, result| result.and_then(|value| {
                    crate::python_public_transport::admission_permit(value.bind(py))
                }).map_err(crate::python_public_transport::transport_callback_error))
                    .map_err(crate::Error::Runtime)?.cancel_on_drop().await
                    .unwrap_or_else(|| Err(crate::Error::Runtime("admission dispatcher stopped".into())))
            })
        }));
        Ok(())
    }
    #[classmethod]
    #[pyo3(signature=(endpoint,registry,specs=None,timeout_ms=30000,plans=None))]
    fn from_registry(
        _class: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
        endpoint: &Bound<'_, PyAny>,
        registry: &crate::python_discovery::NativeServiceRegistry,
        specs: Option<&Bound<'_, PyAny>>,
        timeout_ms: u64,
        plans:Option<&Bound<'_,pyo3::types::PyDict>>,
    ) -> PyResult<Self> {
        let endpoint: crate::transport::Endpoint = crate::python_protocol::from_python(endpoint)?;
        let mut specs:indexmap::IndexMap<String,crate::discovery::LoadBalanceSpec> = specs
            .map(crate::python_protocol::from_python)
            .transpose()?
            .unwrap_or_default();
        if let Some(plans)=plans {
            for (_,plan) in plans.iter() {
                let plan=plan.extract::<PyRef<'_,crate::python::PythonCompiledGraph>>()?;
                for (node,definition) in plan.plan.interface_nodes.iter().chain(&plan.plan.graph_call_nodes) {
                    let spec = crate::discovery::LoadBalanceSpec::from_strategy_info(definition.load_balance.as_ref())
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    if specs.get(node).is_some_and(|old|old!=&spec) {return Err(PyValueError::new_err(format!("conflicting routing declarations for {node}")));}
                    specs.insert(node.clone(),spec);
                }
            }
        }
        let registry = registry.registry();
        py.without_gil(|| {
            let timeout = Duration::from_millis(timeout_ms);
            let handlers = Arc::new(
                crate::transport::registry::HandlerRegistry::new(
                    Duration::from_secs(300),
                )
                .map_err(error)?,
            );
            Ok(Self {
                network: Arc::new(
                    crate::transport::network::NativeTransport::from_registry(
                        endpoint, handlers, registry, specs, timeout,
                    )
                    .map_err(error)?,
                ),
            })
        })
    }
    #[new]
    #[pyo3(signature=(endpoint,resolver,timeout_ms=30000))]
    fn new(
        py: Python<'_>,
        endpoint: &Bound<'_, PyAny>,
        resolver: Py<PyAny>,
        timeout_ms: u64,
    ) -> PyResult<Self> {
        let endpoint: crate::transport::Endpoint = crate::python_protocol::from_python(endpoint)?;
        let resolve = Arc::new(move |request: &crate::protocol::RequestKey, node: &str| {
            omni_native_runtime::bindings::python::with_python(|py| -> PyResult<_> {
                let result = resolver.call1(
                    py,
                    (
                        PythonRequestKey {
                            request: request.clone(),
                        },
                        node,
                    ),
                )?;
                crate::python_protocol::from_python(result.bind(py))
            })
            .map_err(|e| crate::Error::Runtime(e.to_string()))
        });
        py.without_gil(|| {
            let registry = Arc::new(
                crate::transport::registry::HandlerRegistry::new(
                    Duration::from_secs(300),
                )
                .map_err(error)?,
            );
            Ok(Self {
                network: Arc::new(
                    crate::transport::network::NativeTransport::new(
                        endpoint,
                        registry,
                        resolve,
                        Duration::from_millis(timeout_ms),
                    )
                    .map_err(error)?,
                ),
            })
        })
    }
    fn receive(&self, py: Python<'_>, path: &str, wire: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let wire = crate::python_protocol::from_python(wire)?;
        let reply = py
            .without_gil(|| self.network.receive(path, &wire))
            .map_err(error)?;
        crate::python_payload::to_py(py, &reply)
    }
    fn flush(&self, py: Python<'_>, request: &PythonRequestKey) -> PyResult<()> {
        let request = request.request.clone();
        py.without_gil(|| self.network.flush(&request));
        Ok(())
    }
}

#[pyclass(name = "RpcReply", module = "omni_flow.control_flow._native")]
struct PythonRpcReply {
    reply: rpc::ReplyHandle,
}
#[pymethods]
impl PythonRpcReply {
    fn complete(&self, py: Python<'_>, response: &Bound<'_, PyAny>) -> PyResult<()> {
        let value = crate::python_protocol::from_python(response)?;
        py.without_gil(|| self.reply.complete(value))
            .map_err(error)
    }
    fn fail(&self, py: Python<'_>, message: &str) -> PyResult<()> {
        py.without_gil(|| self.reply.fail(message)).map_err(error)
    }
}

struct RoleAdmissionPermit(crate::roles::service::InboundAdmission);
impl crate::transport::registry::AdmissionPermit for RoleAdmissionPermit {
    fn bind_dp(&mut self,dp:i64)->crate::Result<()> {self.0.bind_dp(dp)}
    fn commit(&mut self) {
        self.0.commit();
    }
}

#[pyclass(
    name = "DataDeliveryPolicies",
    module = "omni_flow.control_flow._native"
)]
struct PythonDeliveryPolicies {
    policies: crate::transport::delivery::DeliveryPolicies,
}
#[pymethods]
impl PythonDeliveryPolicies {
    #[new]
    fn new(role: &str, config: &Bound<'_, PyAny>, global: &Bound<'_, PyAny>) -> PyResult<Self> {
        let config = crate::python_protocol::from_python(config)?;
        let global = crate::python_protocol::from_python(global)?;
        Ok(Self {
            policies: crate::transport::delivery::DeliveryPolicies::parse(role, &config, &global)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        })
    }
    fn for_node(&self, node: &str) -> f64 {
        let policy = self.policies.for_node(node);
        policy.timeout_s
    }
}
