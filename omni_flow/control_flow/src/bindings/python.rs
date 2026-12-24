//! Optional Python input/output boundary; all graph and reducer decisions stay
//! native, and no Python callback or Python implementation is imported here.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::graph::compiler::{self, CompileError, CompiledGraph};
use crate::graph::model::StructuredGraph;
use crate::graph::parser::{build_structured_graph, RecordedGraph};
use crate::protocol::codec::{event_from_wire, event_to_wire};
use crate::protocol::events::ActivationOutcome;
use crate::protocol::ids::PROTOCOL_VERSION;
use crate::protocol::Index;
use crate::python_roles::PythonRequestKey;
use crate::runtime::node::NodeRuntime;
use crate::Error;
use pyo3::create_exception;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyInt};
use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex, MutexGuard};

create_exception!(_native, GraphCompileError, PyValueError);
create_exception!(_native, AmbiguousJoinScopeError, GraphCompileError);
create_exception!(
    _native,
    DeadStronglyConnectedComponentError,
    GraphCompileError
);
create_exception!(_native, FoldedPathAnchorError, GraphCompileError);
create_exception!(_native, ProtocolInvariantError, PyValueError);
create_exception!(_native, RuntimeInvariantError, PyRuntimeError);

fn parse<T: DeserializeOwned>(raw: &str) -> PyResult<T> {
    serde_json::from_str(raw).map_err(|error| PyValueError::new_err(error.to_string()))
}
fn encode<T: Serialize>(value: &T) -> PyResult<String> {
    serde_json::to_string(value).map_err(|error| PyValueError::new_err(error.to_string()))
}
fn compile_error(error: CompileError) -> PyErr {
    let message = error.to_string();
    match error {
        CompileError::Graph(_) => GraphCompileError::new_err(message),
        CompileError::AmbiguousJoinScope(_) => AmbiguousJoinScopeError::new_err(message),
        CompileError::DeadStronglyConnectedComponent(_) => {
            DeadStronglyConnectedComponentError::new_err(message)
        }
        CompileError::FoldedPathAnchor(_) => FoldedPathAnchorError::new_err(message),
    }
}
fn runtime_error(error: Error) -> PyErr {
    match error {
        Error::Protocol(_) => ProtocolInvariantError::new_err(error.to_string()),
        _ => RuntimeInvariantError::new_err(error.to_string()),
    }
}
pub(crate) fn outcome(value: &str) -> PyResult<ActivationOutcome> {
    serde_json::from_value(Value::String(value.into()))
        .map_err(|error| PyValueError::new_err(error.to_string()))
}
fn required<'a>(value: Option<&'a str>, operation: &str, name: &str) -> PyResult<&'a str> {
    value.ok_or_else(|| PyValueError::new_err(format!("{operation} requires {name}")))
}

#[pyfunction]
fn build_graph(py: Python<'_>, recorded_graph: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let input: RecordedGraph =
        serde_json::from_value(crate::python_runtime_buckets::graph_value(recorded_graph)?)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let graph = py.without_gil(|| build_structured_graph(&input).map_err(compile_error))?;
    Py::new(py,crate::python_graph_collection::values::PythonGraph::from_core(py,graph)).map(Py::into_any)
}

#[pyfunction]
fn compile_graph(py: Python<'_>, structured_graph: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let input = crate::python_graph_collection::values::graph_snapshot(structured_graph)?;
    let value = py.without_gil(|| {
        let compiled = compiler::compile_graph(&input).map_err(compile_error)?;
        serde_json::to_value(&compiled).map_err(|error| PyValueError::new_err(error.to_string()))
    })?;
    crate::python_payload::to_py(py, &value)
}

#[pyfunction]
fn validate_event(py: Python<'_>, event: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let input: Value = crate::python_protocol::from_python(event)?;
    let value = py.without_gil(|| {
        let event = event_from_wire(&input).map_err(runtime_error)?;
        event_to_wire(&event).map_err(runtime_error)
    })?;
    crate::python_payload::to_py(py, &value)
}

#[pyfunction]
fn event_id(activation_id: &str, source_node: &str, yield_ordinal: Index) -> String {
    crate::protocol::ids::event_id(activation_id, source_node, yield_ordinal)
}
#[pyfunction]
#[pyo3(signature = (event_id, route_id, target_node, group_id, slot_id, broadcast_ordinal=Index::ZERO))]
#[pyo3(
    text_signature = "(event_id, route_id, target_node, group_id, slot_id, broadcast_ordinal=0)"
)]
fn delivery_id(
    event_id: &str,
    route_id: &str,
    target_node: &str,
    group_id: &str,
    slot_id: &str,
    broadcast_ordinal: Index,
) -> String {
    crate::protocol::ids::delivery_id(
        event_id,
        route_id,
        target_node,
        group_id,
        slot_id,
        broadcast_ordinal,
    )
}

impl<'py> FromPyObject<'py> for Index {
    fn extract_bound(value: &Bound<'py, PyAny>) -> PyResult<Self> {
        if !value.is_instance_of::<PyInt>() || value.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err(
                "index must be a non-negative integer",
            ));
        }
        value
            .str()?
            .to_str()?
            .parse()
            .map_err(|error: Error| PyValueError::new_err(error.to_string()))
    }
}

/// Immutable graph storage is shared with reducers through Arc rather than
/// repeatedly decoding, copying or walking the graph on each delivery.
#[pyclass(name = "CompiledGraph", module = "omni_flow.control_flow._native")]
pub(crate) struct PythonCompiledGraph {
    pub(crate) plan: Arc<CompiledGraph>,
    // The exact compilation input, never reconstructed from mutable SDK views.
    // Older serialized plans do not carry graph-level parameter definitions.
    pub(crate) source_graph: Option<Arc<StructuredGraph>>,
}
#[pymethods]
impl PythonCompiledGraph {
    #[new]
    fn new(py: Python<'_>, structured_graph: &Bound<'_, PyAny>) -> PyResult<Self> {
        let graph = crate::python_graph_collection::values::graph_snapshot(structured_graph)?;
        py.without_gil(|| {
            let plan = compiler::compile_graph(&graph).map_err(compile_error)?;
            Ok(Self {
                plan: Arc::new(plan),
                source_graph: Some(graph),
            })
        })
    }
    #[staticmethod]
    fn from_json(py: Python<'_>, compiled_graph_json: &str) -> PyResult<Self> {
        py.without_gil(|| {
            let plan: CompiledGraph = parse(compiled_graph_json)?;
            let errors = compiler::validate_static_plan(&plan);
            if !errors.is_empty() {
                return Err(GraphCompileError::new_err(errors.join("; ")));
            }
            Ok(Self {
                plan: Arc::new(plan),
                source_graph: None,
            })
        })
    }
    fn to_json(&self, py: Python<'_>) -> PyResult<String> {
        py.without_gil(|| encode(&*self.plan))
    }
    #[pyo3(signature = (operation, node=None, group=None, slot=None))]
    pub(crate) fn query(
        &self,
        py: Python<'_>,
        operation: &str,
        node: Option<&str>,
        group: Option<&str>,
        slot: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        if let Some(value) =
            crate::python_compiled_views::query(self, py, operation, node, group, slot)?
        {
            return Ok(value);
        }
        let value = py.without_gil(|| {
            let node_value = || required(node, operation, "node");
            let group_value = || required(group, operation, "group");
            let value = match operation {
                "nodes" => json!(self.plan.nodes()),
                "interface_nodes" => json!(self.plan.interface_nodes),
                "graph_call_nodes" => json!(self.plan.graph_call_nodes),
                "edges" => json!(self.plan.edges),
                "edges_out_of" => json!(self.plan.edges_out_of),
                "sccs" => json!(self.plan.sccs),
                "component_of" => json!(self.plan.component_of),
                "condensation_successors" => json!(self.plan.condensation_successors),
                "condensation_predecessors" => json!(self.plan.condensation_predecessors),
                "ports" => json!(self.plan.ports.iter().collect::<Vec<_>>()),
                "groups" => json!(self.plan.groups.iter().collect::<Vec<_>>()),
                "edges_into" => json!(self.plan.edges_into.iter().collect::<Vec<_>>()),
                "or_groups" => json!(self.plan.or_groups(node_value()?)),
                "group_plan" => json!(self
                    .plan
                    .group_plan(node_value()?, group_value()?)
                    .map_err(runtime_error)?),
                "group_kind" => json!(self
                    .plan
                    .group_kind(node_value()?, group_value()?)
                    .map_err(runtime_error)?),
                "join_scope_for" => json!(self
                    .plan
                    .join_scope_for(node_value()?, group_value()?)
                    .map_err(runtime_error)?),
                "route_matcher" => json!(self
                    .plan
                    .route_matcher(
                        node_value()?,
                        group_value()?,
                        required(slot, operation, "slot")?
                    )
                    .map_err(runtime_error)?),
                "has_bucket" => json!(self
                    .plan
                    .has_bucket(node_value()?, group_value()?)
                    .map_err(runtime_error)?),
                "is_join" => json!(self
                    .plan
                    .is_join(node_value()?, group_value()?)
                    .map_err(runtime_error)?),
                "is_abc_merge_node" => json!(self.plan.is_abc_merge_node(node_value()?)),
                "slots" => json!(self
                    .plan
                    .slots(node_value()?, group_value()?)
                    .map_err(runtime_error)?),
                "direct_predecessors" => json!(self
                    .plan
                    .direct_predecessors(node_value()?, group_value()?)
                    .map_err(runtime_error)?),
                "slot_required_fields" => json!(self
                    .plan
                    .slot_required_fields(node_value()?, group_value()?)
                    .map_err(runtime_error)?),
                "dst_input_keys" => json!(self
                    .plan
                    .dst_input_keys(node_value()?, group_value()?)
                    .map_err(runtime_error)?),
                "is_slb" => json!(self.plan.is_slb(node_value()?)),
                "gc_sink_kind" => json!(self.plan.gc_sink_kind(node_value()?, group_value()?)),
                "input_name_map" => json!(self.plan.input_name_map(node_value()?)),
                "input_devices" => json!(self.plan.input_devices(node_value()?, group_value()?)),
                "output_name_map" => json!(self.plan.output_name_map(node_value()?)),
                "name_map_pairs" => json!(self.plan.name_map_pairs(node_value()?)),
                "passthrough_keys" => json!(self.plan.passthrough_keys(node_value()?)),
                "config_for" => json!(self.plan.config_for(node_value()?)),
                "batching_strategy" => json!(self.plan.batching_strategy(node_value()?)),
                "field_count_thresholds" => json!(self.plan.field_count_thresholds(node_value()?)),
                "field_dynamic_count" => json!(self.plan.field_dynamic_count(node_value()?)),
                "validate_static_plan" => json!(compiler::validate_static_plan(&self.plan)),
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown compiled graph query {operation:?}"
                    )))
                }
            };
            Ok::<_, PyErr>(value)
        })?;
        crate::python_payload::to_py(py, &value)
    }
    #[getter]
    fn nodes(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.query(py, "nodes", None, None, None)
    }
    #[getter]
    fn ports(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.query(py, "ports", None, None, None)
    }
    #[getter]
    fn groups(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.query(py, "groups", None, None, None)
    }
    #[getter]
    fn edges(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.query(py, "edges", None, None, None)
    }
    #[getter]
    fn edges_into(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.query(py, "edges_into", None, None, None)
    }
    #[getter]
    fn edges_out_of(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.query(py, "edges_out_of", None, None, None)
    }
    #[getter]
    fn sccs(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.query(py, "sccs", None, None, None)
    }
    #[getter]
    fn component_of(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.query(py, "component_of", None, None, None)
    }
    #[getter]
    fn condensation_successors(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.query(py, "condensation_successors", None, None, None)
    }
    #[getter]
    fn condensation_predecessors(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.query(py, "condensation_predecessors", None, None, None)
    }
    #[getter]
    fn interface_nodes(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::python_compiled_views::declaration_nodes(self, py, false)
    }
    #[getter]
    fn graph_call_nodes(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::python_compiled_views::declaration_nodes(self, py, true)
    }
    fn or_groups(&self, py: Python<'_>, node: &str) -> PyResult<Py<PyAny>> {
        self.query(py, "or_groups", Some(node), None, None)
    }
    fn is_abc_merge_node(&self, py: Python<'_>, node: &str) -> PyResult<Py<PyAny>> {
        self.query(py, "is_abc_merge_node", Some(node), None, None)
    }
    fn is_slb(&self, py: Python<'_>, node: &str) -> PyResult<Py<PyAny>> {
        self.query(py, "is_slb", Some(node), None, None)
    }
    fn input_name_map(&self, py: Python<'_>, node: &str) -> PyResult<Py<PyAny>> {
        self.query(py, "input_name_map", Some(node), None, None)
    }
    fn output_name_map(&self, py: Python<'_>, node: &str) -> PyResult<Py<PyAny>> {
        self.query(py, "output_name_map", Some(node), None, None)
    }
    fn name_map_pairs(&self, py: Python<'_>, node: &str) -> PyResult<Py<PyAny>> {
        self.query(py, "name_map_pairs", Some(node), None, None)
    }
    fn passthrough_keys(&self, py: Python<'_>, node: &str) -> PyResult<Py<PyAny>> {
        self.query(py, "passthrough_keys", Some(node), None, None)
    }
    fn config_for(&self, py: Python<'_>, node: &str) -> PyResult<Py<PyAny>> {
        self.query(py, "config_for", Some(node), None, None)
    }
    fn batching_strategy(&self, py: Python<'_>, node: &str) -> PyResult<Py<PyAny>> {
        self.query(py, "batching_strategy", Some(node), None, None)
    }
    fn field_count_thresholds(&self, py: Python<'_>, node: &str) -> PyResult<Py<PyAny>> {
        self.query(py, "field_count_thresholds", Some(node), None, None)
    }
    fn field_dynamic_count(&self, py: Python<'_>, node: &str) -> PyResult<Py<PyAny>> {
        self.query(py, "field_dynamic_count", Some(node), None, None)
    }
    fn group_plan(&self, py: Python<'_>, node: &str, group: &str) -> PyResult<Py<PyAny>> {
        self.query(py, "group_plan", Some(node), Some(group), None)
    }
    fn join_scope_for(&self, py: Python<'_>, node: &str, group: &str) -> PyResult<Py<PyAny>> {
        self.query(py, "join_scope_for", Some(node), Some(group), None)
    }
    fn group_kind(&self, py: Python<'_>, node: &str, group: &str) -> PyResult<Py<PyAny>> {
        self.query(py, "group_kind", Some(node), Some(group), None)
    }
    fn direct_predecessors(&self, py: Python<'_>, node: &str, group: &str) -> PyResult<Py<PyAny>> {
        self.query(py, "direct_predecessors", Some(node), Some(group), None)
    }
    fn dst_input_keys(&self, py: Python<'_>, node: &str, group: &str) -> PyResult<Py<PyAny>> {
        self.query(py, "dst_input_keys", Some(node), Some(group), None)
    }
    fn slot_required_fields(&self, py: Python<'_>, node: &str, group: &str) -> PyResult<Py<PyAny>> {
        self.query(py, "slot_required_fields", Some(node), Some(group), None)
    }
    fn has_bucket(&self, py: Python<'_>, node: &str, group: &str) -> PyResult<Py<PyAny>> {
        self.query(py, "has_bucket", Some(node), Some(group), None)
    }
    fn is_join(&self, py: Python<'_>, node: &str, group: &str) -> PyResult<Py<PyAny>> {
        self.query(py, "is_join", Some(node), Some(group), None)
    }
    fn slots(&self, py: Python<'_>, node: &str, group: &str) -> PyResult<Py<PyAny>> {
        self.query(py, "slots", Some(node), Some(group), None)
    }
    fn gc_sink_kind(&self, py: Python<'_>, node: &str, group: &str) -> PyResult<Py<PyAny>> {
        self.query(py, "gc_sink_kind", Some(node), Some(group), None)
    }
    fn input_devices(&self, py: Python<'_>, node: &str, group: &str) -> PyResult<Py<PyAny>> {
        self.query(py, "input_devices", Some(node), Some(group), None)
    }
    fn route_matcher(
        &self,
        py: Python<'_>,
        node: &str,
        group: &str,
        slot: &str,
    ) -> PyResult<Py<PyAny>> {
        self.query(py, "route_matcher", Some(node), Some(group), Some(slot))
    }
}

#[pyclass(name = "NodeRuntime", module = "omni_flow.control_flow._native")]
pub(crate) struct PythonNodeRuntime {
    inner: Arc<Mutex<NodeRuntime>>,
}
impl PythonNodeRuntime {
    pub(crate) fn from_shared(inner: Arc<Mutex<NodeRuntime>>) -> Self {
        Self { inner }
    }

    pub(crate) fn state(&self) -> PyResult<MutexGuard<'_, NodeRuntime>> {
        self.inner
            .lock()
            .map_err(|_| RuntimeInvariantError::new_err("native node state mutex is poisoned"))
    }
}
#[pymethods]
impl PythonNodeRuntime {
    #[new]
    #[pyo3(signature = (plan, node_key=None))]
    fn new(plan: &PythonCompiledGraph, node_key: Option<String>) -> Self {
        Self {
            inner: Arc::new(Mutex::new(NodeRuntime::new(plan.plan.clone(), node_key))),
        }
    }
    fn handle(
        &self,
        py: Python<'_>,
        event: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let event = crate::python_runtime_codec::event_from_python(event)?;
        let actions = py.without_gil(|| {
            let actions = self
                .state()?
                .handle(event)
                .map_err(runtime_error)?;
            Ok::<_, PyErr>(actions)
        })?;
        crate::python_runtime_codec::actions_to_python(py, actions)
    }
    #[pyo3(signature = (activation_id, outcome="DONE", reason=None, request=None))]
    fn complete_activation(
        &self,
        py: Python<'_>,
        activation_id: &str,
        outcome: &str,
        reason: Option<&str>,
        request: Option<&PythonRequestKey>,
    ) -> PyResult<Py<PyAny>> {
        let request = request.map(|request| request.request.clone());
        let actions = py.without_gil(|| {
            let actions = self
                .state()?
                .complete_activation(
                    activation_id,
                    crate::python::outcome(outcome)?,
                    reason,
                    request.as_ref(),
                )
                .map_err(runtime_error)?;
            Ok::<_, PyErr>(actions)
        })?;
        crate::python_runtime_codec::actions_to_python(py, actions)
    }
    fn discard_request(&self, py: Python<'_>, request: &PythonRequestKey) -> PyResult<()> {
        let request = request.request.clone();
        py.without_gil(|| {
            self.state()?
                .discard_request(&request)
                .map_err(runtime_error)
        })
    }
    #[pyo3(signature = (request, outcome="CANCELLED", reason=None))]
    fn fence_request(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        outcome: &str,
        reason: Option<String>,
    ) -> PyResult<()> {
        let request = request.request.clone();
        py.without_gil(|| {
            self.state()?
                .fence_request(&request, crate::python::outcome(outcome)?, reason);
            Ok(())
        })
    }
    fn release_request_tombstone(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
    ) -> PyResult<()> {
        let request = request.request.clone();
        py.without_gil(|| {
            self.state()?.release_request_tombstone(&request);
            Ok(())
        })
    }
    fn retains_request_data(&self, py: Python<'_>, request: &PythonRequestKey) -> PyResult<bool> {
        let request = request.request.clone();
        py.without_gil(|| Ok(self.state()?.retains_request_data(&request)))
    }
    fn running_activations(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values = py.without_gil(|| {
            let values: Vec<_> = self.state()?.running_activations().cloned().collect();
            Ok::<_, PyErr>(values)
        })?;
        crate::python_runtime_codec::actions_to_python(
            py,
            values
                .into_iter()
                .map(crate::runtime::models::RuntimeAction::Activation)
                .collect(),
        )
    }
    #[getter]
    fn closed(&self, py: Python<'_>) -> PyResult<bool> {
        py.without_gil(|| Ok(self.state()?.is_closed()))
    }
    fn diagnostic_state(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value = py.without_gil(|| Ok::<_, PyErr>(self.state()?.diagnostic_state()))?;
        crate::python_runtime_codec::node_diagnostics_to_python(py, &value)
    }
    fn emit_or_gate(&self, py: Python<'_>, action: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let action = crate::python_runtime_codec::action_from_python(action)?;
        let actions =
            py.without_gil(|| self.state()?.emit_or_gate(action).map_err(runtime_error))?;
        crate::python_runtime_codec::actions_to_python(py, actions)
    }
    fn snapshot(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value = py.without_gil(|| Ok::<_, PyErr>(self.state()?.snapshot()))?;
        crate::python_payload::to_py(py, &value)
    }
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        py.without_gil(|| {
            self.state()?.close();
            Ok(())
        })
    }
}

/// Business parsers hash encoded source identities once, never MM payloads.
#[pyfunction]
fn request_media_ids(py: Python<'_>, sources: Vec<pyo3::pybacked::PyBackedStr>) -> Vec<String> {
    use blake2::{Blake2b, Digest, digest::consts::U32};
    py.without_gil(|| sources.iter().map(|source| {
        let (domain, material) = match source.strip_prefix("data:").and_then(|s| s.split_once(',')) {
            Some((header, body)) if header.to_ascii_lowercase().ends_with(";base64") => ("base64", body),
            _ => ("uri", source.as_ref()),
        };
        let hash = Blake2b::<U32>::digest(material.as_bytes());
        format!("media:{domain}:{hash:x}")
    }).collect())
}

pub(crate) fn register_python(py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<crate::python_registered_handlers::NativeRegisteredHandlers>()?;
    crate::python_runtime_ledgers::register(module)?;
    crate::python_runtime_buckets::register(module)?;
    crate::python_runtime_diagnostics::register(module)?;
    crate::python_runtime_activity::register(module)?;
    crate::python_runtime_results::register(module)?;
    crate::python_runtime_forward::register(module)?;
    crate::python_deterministic::register(module)?;
    crate::python_timeline_sdk::register(module)?;
    crate::python_adapters::register(module)?;
    crate::python_shutdown::register(module)?;
    crate::python_payload::register(module)?;
    crate::python_runtime_codec::register(module)?;
    crate::python_startup::register(module)?;
    crate::python_protocol::register(module)?;
    module.add("API_VERSION", 1)?;
    module.add("PROTOCOL_VERSION", PROTOCOL_VERSION)?;
    module.add("GraphCompileError", py.get_type::<GraphCompileError>())?;
    module.add(
        "AmbiguousJoinScopeError",
        py.get_type::<AmbiguousJoinScopeError>(),
    )?;
    module.add(
        "DeadStronglyConnectedComponentError",
        py.get_type::<DeadStronglyConnectedComponentError>(),
    )?;
    module.add(
        "FoldedPathAnchorError",
        py.get_type::<FoldedPathAnchorError>(),
    )?;
    module.add(
        "ProtocolInvariantError",
        py.get_type::<ProtocolInvariantError>(),
    )?;
    module.add(
        "RuntimeInvariantError",
        py.get_type::<RuntimeInvariantError>(),
    )?;
    module.add_function(wrap_pyfunction!(build_graph, module)?)?;
    module.add_function(wrap_pyfunction!(compile_graph, module)?)?;
    module.add_function(wrap_pyfunction!(validate_event, module)?)?;
    module.add_function(wrap_pyfunction!(event_id, module)?)?;
    module.add_function(wrap_pyfunction!(delivery_id, module)?)?;
    module.add_class::<PythonCompiledGraph>()?;
    crate::python_compiled_views::register(module)?;
    crate::python_graph_define::register(module)?;
    module.add_class::<PythonNodeRuntime>()?;
    crate::python_roles::register(module)?;
    crate::python_execution::register(module)?;
    crate::python_transport::register(module)?;
    crate::python_discovery::register(module)?;
    crate::python_graph_collection::register(module)?;
    crate::python_support::register(module)?;
    crate::python_admission::register(module)?;
    crate::python_observability::register(module)?;
    crate::python_session_lock::register(module)?;
    crate::python_role_config::register(module)?;
    crate::python_resources::register(module)?;
    crate::python_batching::register(module)?;
    crate::python_hooks::register(module)?;
    crate::python_extensions::register(module)?;
    crate::python_http::register(module)?;
    crate::python_http_graph::register(module)?;
    module.add_function(wrap_pyfunction!(request_media_ids, module)?)?;
    crate::python_realtime::register(module)?;
    crate::python_native_http_route::register(module)?;
    crate::python_entry_playback::register(module)?;
    crate::python_lease::register(module)?;
    crate::python_lease_mailbox::register(module)?;
    crate::python_subscribers::register(module)?;
    crate::python_no_resources::register(module)?;
    crate::python_verification::register(module)?;
    crate::python_sdk_discovery::register(module)?;
    crate::python_sdk_registry::register(module)?;
    crate::python_cancel::register(module)?;
    crate::python_graph_call::register(module)?;
    crate::python_role_lifecycle::register(module)?;
    omni_native_runtime::bindings::business::register(module)?;
    #[cfg(target_os = "linux")]
    omni_native_runtime::bindings::process::register(module)?;
    Ok(())
}
