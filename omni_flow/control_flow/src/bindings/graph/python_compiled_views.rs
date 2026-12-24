//! Immutable compiled graph values at the Python boundary.
//! Plans and reducers exchange these native values directly, without SDK DTOs.
use crate::graph::compiler::*;
use crate::python::PythonCompiledGraph;
use indexmap::IndexMap;
use pyo3::{
    exceptions::{PyKeyError, PyValueError},
    prelude::*,
    types::{PyDict, PyFrozenSet, PyTuple},
    IntoPyObjectExt, PyClass,
};
use std::{collections::BTreeSet, sync::Arc};

fn error(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}
fn runtime_error(e: crate::Error) -> PyErr {
    crate::python::RuntimeInvariantError::new_err(e.to_string())
}
fn frozen(py: Python<'_>, values: &BTreeSet<String>) -> PyResult<Py<PyAny>> {
    Ok(PyFrozenSet::new(py, values)?.into_any().unbind())
}
fn tuple_values<T: PyClass<BaseType = PyAny>>(
    py: Python<'_>,
    values: impl IntoIterator<Item = T>,
) -> PyResult<Py<PyAny>> {
    let objects = values
        .into_iter()
        .map(|v| Py::new(py, v))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyTuple::new(py, objects)?.into_any().unbind())
}
fn strings(py: Python<'_>, values: &[String]) -> PyResult<Py<PyAny>> {
    Ok(PyTuple::new(py, values)?.into_any().unbind())
}
fn kind(py: Python<'_>, value: GroupKind) -> PyResult<Py<PyAny>> {
    // Preserve the existing public Enum singleton identities at this boundary.
    let name = match value {
        GroupKind::Direct => "DIRECT",
        GroupKind::PrefixJoin => "PREFIX_JOIN",
        GroupKind::Abc => "ABC",
    };
    Ok(py
        .import("omni_flow.control_flow.sdk.graph")?
        .getattr("GroupKind")?
        .getattr(name)?
        .unbind())
}
fn thresholds(py: Python<'_>, values: &IndexMap<String, CountThreshold>) -> PyResult<Py<PyAny>> {
    let out = PyDict::new(py);
    for (key, value) in values {
        let raw = crate::python_payload::to_py(py, &value.value())?;
        let value = if raw.bind(py).is_instance_of::<pyo3::types::PyList>() {
            PyTuple::new(py, raw.bind(py).try_iter()?.collect::<PyResult<Vec<_>>>()?)?
                .into_any()
                .unbind()
        } else {
            raw
        };
        out.set_item(key, value)?;
    }
    Ok(out.into_any().unbind())
}

#[pyclass(
    name = "ActivationPort",
    module = "omni_flow.control_flow._native",
    frozen
)]
#[derive(Clone)]
pub(crate) struct PythonActivationPort {
    pub(crate) value: ActivationPort,
}
#[pymethods]
impl PythonActivationPort {
    #[new]
    #[pyo3(signature=(node_key,group_id,signal_kind="DATA_FORWARD"))]
    fn new(node_key: String, group_id: String, signal_kind: &str) -> Self {
        Self {
            value: ActivationPort {
                node_key,
                group_id,
                signal_kind: signal_kind.into(),
            },
        }
    }
    #[getter]
    fn key(&self) -> String {
        self.value.key()
    }
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        PyTuple::new(
            py,
            [
                &self.value.node_key,
                &self.value.group_id,
                &self.value.signal_kind,
            ],
        )?
        .hash()
    }
    fn __lt__(&self, other: &Self) -> bool {
        self.value < other.value
    }
    fn __le__(&self, other: &Self) -> bool {
        self.value <= other.value
    }
    fn __gt__(&self, other: &Self) -> bool {
        self.value > other.value
    }
    fn __ge__(&self, other: &Self) -> bool {
        self.value >= other.value
    }
    fn __eq__(&self, other: &Self) -> bool {
        self.value == other.value
    }
    fn __ne__(&self, other: &Self) -> bool {
        self.value != other.value
    }
    #[getter]
    fn node_key(&self) -> &str {
        &self.value.node_key
    }
    #[getter]
    fn group_id(&self) -> &str {
        &self.value.group_id
    }
    #[getter]
    fn signal_kind(&self) -> &str {
        &self.value.signal_kind
    }
}

#[pyclass(
    name = "FieldMapping",
    module = "omni_flow.control_flow._native",
    frozen
)]
#[derive(Clone)]
pub(crate) struct PythonFieldMapping {
    pub(crate) value: FieldMapping,
}
#[pymethods]
impl PythonFieldMapping {
    #[new]
    fn new(source_field: String, target_field: String) -> Self {
        Self {
            value: FieldMapping {
                source_field,
                target_field,
            },
        }
    }
    fn __eq__(&self, other: &Self) -> bool {
        self.value == other.value
    }
    fn __ne__(&self, other: &Self) -> bool {
        self.value != other.value
    }
    #[getter]
    fn source_field(&self) -> &str {
        &self.value.source_field
    }
    #[getter]
    fn target_field(&self) -> &str {
        &self.value.target_field
    }
}

#[pyclass(
    name = "DataEdge",
    module = "omni_flow.control_flow._native",
    frozen
)]
#[derive(Clone)]
pub(crate) struct PythonDataEdge {
    pub(crate) value: DataEdge,
}
#[pymethods]
impl PythonDataEdge {
    #[new]
    #[pyo3(signature=(edge_id,source_node,target_port,field_mapping,signal_kind="DATA_FORWARD"))]
    fn new(
        edge_id: String,
        source_node: String,
        target_port: &PythonActivationPort,
        field_mapping: &PythonFieldMapping,
        signal_kind: &str,
    ) -> Self {
        Self {
            value: DataEdge {
                edge_id,
                source_node,
                target_port: target_port.value.clone(),
                field_mapping: field_mapping.value.clone(),
                signal_kind: signal_kind.into(),
            },
        }
    }
    fn __eq__(&self, other: &Self) -> bool {
        self.value == other.value
    }
    fn __ne__(&self, other: &Self) -> bool {
        self.value != other.value
    }
    #[getter]
    fn edge_id(&self) -> &str {
        &self.value.edge_id
    }
    #[getter]
    fn source_node(&self) -> &str {
        &self.value.source_node
    }
    #[getter]
    fn target_port(&self) -> PythonActivationPort {
        PythonActivationPort {
            value: self.value.target_port.clone(),
        }
    }
    #[getter]
    fn field_mapping(&self) -> PythonFieldMapping {
        PythonFieldMapping {
            value: self.value.field_mapping.clone(),
        }
    }
    #[getter]
    fn signal_kind(&self) -> &str {
        &self.value.signal_kind
    }
}

#[pyclass(
    name = "RouteMatcher",
    module = "omni_flow.control_flow._native",
    frozen
)]
#[derive(Clone)]
pub(crate) struct PythonRouteMatcher {
    pub(crate) value: RouteMatcher,
}
#[pymethods]
impl PythonRouteMatcher {
    #[new]
    fn new(anchor_node: String, provider_node: String, target_slice: BTreeSet<String>) -> Self {
        Self {
            value: RouteMatcher {
                anchor_node,
                provider_node,
                target_slice,
            },
        }
    }
    #[pyo3(signature=(path,provider_node=None))]
    fn locate_anchor(
        &self,
        path: &Bound<'_, PyAny>,
        provider_node: Option<&str>,
    ) -> PyResult<usize> {
        self.value
            .locate_anchor(
                &crate::python_protocol::from_python::<crate::protocol::TokenPath>(path)?,
                provider_node,
            )
            .map_err(error)
    }
    #[pyo3(signature=(path,provider_node=None))]
    fn matches(&self, path: &Bound<'_, PyAny>, provider_node: Option<&str>) -> PyResult<bool> {
        Ok(self.value.matches(
            &crate::python_protocol::from_python::<crate::protocol::TokenPath>(path)?,
            provider_node,
        ))
    }
    #[pyo3(signature=(path,provider_node=None))]
    fn occurrence_prefix(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyAny>,
        provider_node: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let tokens: crate::protocol::TokenPath =
            crate::python_protocol::from_python::<crate::protocol::TokenPath>(path)?;
        let index = self
            .value
            .locate_anchor(&tokens, provider_node)
            .map_err(error)?;
        let items = path
            .try_iter()?
            .take(index + 1)
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyTuple::new(py, items)?.into_any().unbind())
    }
    fn __eq__(&self, other: &Self) -> bool {
        self.value == other.value
    }
    fn __ne__(&self, other: &Self) -> bool {
        self.value != other.value
    }
    #[getter]
    fn anchor_node(&self) -> &str {
        &self.value.anchor_node
    }
    #[getter]
    fn provider_node(&self) -> &str {
        &self.value.provider_node
    }
    #[getter]
    fn target_slice(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        frozen(py, &self.value.target_slice)
    }
}

#[pyclass(
    name = "SlotPlan",
    module = "omni_flow.control_flow._native",
    frozen
)]
#[derive(Clone)]
pub(crate) struct PythonSlotPlan {
    pub(crate) value: SlotPlan,
}
#[pymethods]
impl PythonSlotPlan {
    #[new]
    #[pyo3(signature=(slot_id,source_node,source_group,fields,route_matcher=None,target_slice=None))]
    fn new(
        slot_id: String,
        source_node: String,
        source_group: String,
        fields: Vec<PyRef<'_, PythonFieldMapping>>,
        route_matcher: Option<&PythonRouteMatcher>,
        target_slice: Option<BTreeSet<String>>,
    ) -> Self {
        Self {
            value: SlotPlan {
                slot_id,
                source_node,
                source_group,
                fields: fields.iter().map(|v| v.value.clone()).collect(),
                route_matcher: route_matcher.map(|v| v.value.clone()),
                target_slice: target_slice.unwrap_or_default(),
            },
        }
    }
    #[getter]
    fn required_fields(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        frozen(py, &self.value.required_fields())
    }
    fn __eq__(&self, other: &Self) -> bool {
        self.value == other.value
    }
    fn __ne__(&self, other: &Self) -> bool {
        self.value != other.value
    }
    #[getter]
    fn slot_id(&self) -> &str {
        &self.value.slot_id
    }
    #[getter]
    fn source_node(&self) -> &str {
        &self.value.source_node
    }
    #[getter]
    fn source_group(&self) -> &str {
        &self.value.source_group
    }
    #[getter]
    fn fields(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        tuple_values(
            py,
            self.value
                .fields
                .iter()
                .cloned()
                .map(|value| PythonFieldMapping { value }),
        )
    }
    #[getter]
    fn route_matcher(&self) -> Option<PythonRouteMatcher> {
        self.value
            .route_matcher
            .clone()
            .map(|value| PythonRouteMatcher { value })
    }
    #[getter]
    fn target_slice(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        frozen(py, &self.value.target_slice)
    }
}

#[pyclass(
    name = "ABCFacetPlan",
    module = "omni_flow.control_flow._native",
    frozen
)]
#[derive(Clone)]
pub(crate) struct PythonABCFacetPlan {
    pub(crate) value: ABCFacetPlan,
}
#[pymethods]
impl PythonABCFacetPlan {
    #[new]
    fn new(
        group_id: String,
        required_fields: BTreeSet<String>,
        trigger_fields: BTreeSet<String>,
        slot_ids: Vec<String>,
    ) -> Self {
        Self {
            value: ABCFacetPlan {
                group_id,
                required_fields,
                trigger_fields,
                slot_ids,
            },
        }
    }
    fn __eq__(&self, other: &Self) -> bool {
        self.value == other.value
    }
    fn __ne__(&self, other: &Self) -> bool {
        self.value != other.value
    }
    #[getter]
    fn group_id(&self) -> &str {
        &self.value.group_id
    }
    #[getter]
    fn required_fields(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        frozen(py, &self.value.required_fields)
    }
    #[getter]
    fn trigger_fields(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        frozen(py, &self.value.trigger_fields)
    }
    #[getter]
    fn slot_ids(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        strings(py, &self.value.slot_ids)
    }
}

#[pyclass(
    name = "JoinScope",
    module = "omni_flow.control_flow._native",
    frozen
)]
#[derive(Clone)]
pub(crate) struct PythonJoinScope {
    pub(crate) value: JoinScope,
}
#[pymethods]
impl PythonJoinScope {
    #[new]
    fn new(
        sink_port: &PythonActivationPort,
        anchor_port: &PythonActivationPort,
        anchor_component: BTreeSet<String>,
        slot_matchers: &Bound<'_, PyDict>,
    ) -> PyResult<Self> {
        let mut matchers = IndexMap::new();
        for (key, value) in slot_matchers.iter() {
            matchers.insert(
                key.extract()?,
                value
                    .extract::<PyRef<'_, PythonRouteMatcher>>()?
                    .value
                    .clone(),
            );
        }
        Ok(Self {
            value: JoinScope {
                sink_port: sink_port.value.clone(),
                anchor_port: anchor_port.value.clone(),
                anchor_component,
                slot_matchers: matchers,
            },
        })
    }
    fn matcher_for(&self, slot_id: &str) -> PyResult<PythonRouteMatcher> {
        Ok(PythonRouteMatcher {
            value: self
                .value
                .matcher_for(slot_id)
                .map_err(|e| PyKeyError::new_err(e.to_string()))?
                .clone(),
        })
    }
    fn __eq__(&self, other: &Self) -> bool {
        self.value == other.value
    }
    fn __ne__(&self, other: &Self) -> bool {
        self.value != other.value
    }
    #[getter]
    fn sink_port(&self) -> PythonActivationPort {
        PythonActivationPort {
            value: self.value.sink_port.clone(),
        }
    }
    #[getter]
    fn anchor_port(&self) -> PythonActivationPort {
        PythonActivationPort {
            value: self.value.anchor_port.clone(),
        }
    }
    #[getter]
    fn anchor_component(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        frozen(py, &self.value.anchor_component)
    }
    #[getter]
    fn slot_matchers(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let out = PyDict::new(py);
        for (key, value) in &self.value.slot_matchers {
            out.set_item(
                key,
                Py::new(
                    py,
                    PythonRouteMatcher {
                        value: value.clone(),
                    },
                )?,
            )?;
        }
        Ok(out.into_any().unbind())
    }
}

#[derive(Clone)]
enum GroupStorage {
    Owned(Arc<GroupPlan>),
    Plan {
        plan: Arc<CompiledGraph>,
        key: (String, String),
    },
}
#[pyclass(
    name = "GroupPlan",
    module = "omni_flow.control_flow._native",
    frozen
)]
#[derive(Clone)]
pub(crate) struct PythonGroupPlan {
    storage: GroupStorage,
}
impl PythonGroupPlan {
    pub(crate) fn owned(value: GroupPlan) -> Self {
        Self {
            storage: GroupStorage::Owned(Arc::new(value)),
        }
    }
    pub(crate) fn from_plan(plan: Arc<CompiledGraph>, node: &str, group: &str) -> PyResult<Self> {
        plan.group_plan(node, group).map_err(runtime_error)?;
        Ok(Self {
            storage: GroupStorage::Plan {
                plan,
                key: (node.into(), group.into()),
            },
        })
    }
    pub(crate) fn value(&self) -> &GroupPlan {
        match &self.storage {
            GroupStorage::Owned(value) => value,
            GroupStorage::Plan { plan, key } => &plan.groups[key],
        }
    }
}
#[pymethods]
impl PythonGroupPlan {
    #[new]
    #[pyo3(signature=(port,kind,required_fields,slots,join_scope=None,count_thresholds=None,source_groups=None,order_lane_id=None,order_expected_groups=None,abc_facets=None,abc_occurrence_anchor=None))]
    fn new(
        port: &PythonActivationPort,
        kind: &Bound<'_, PyAny>,
        required_fields: BTreeSet<String>,
        slots: Vec<PyRef<'_, PythonSlotPlan>>,
        join_scope: Option<&PythonJoinScope>,
        count_thresholds: Option<&Bound<'_, PyDict>>,
        source_groups: Option<Vec<String>>,
        order_lane_id: Option<String>,
        order_expected_groups: Option<Vec<String>>,
        abc_facets: Option<Vec<PyRef<'_, PythonABCFacetPlan>>>,
        abc_occurrence_anchor: Option<String>,
    ) -> PyResult<Self> {
        let name: String = kind
            .getattr("value")
            .unwrap_or_else(|_| kind.clone())
            .extract()?;
        let kind = match name.as_str() {
            "DIRECT" => GroupKind::Direct,
            "PREFIX_JOIN" => GroupKind::PrefixJoin,
            "ABC" => GroupKind::Abc,
            _ => return Err(error("unknown group kind")),
        };
        let counts = match count_thresholds {
            Some(values) => {
                serde_json::from_value(crate::python_runtime_buckets::model_value(values.as_any())?)
                    .map_err(error)?
            }
            None => IndexMap::new(),
        };
        Ok(Self::owned(GroupPlan {
            port: port.value.clone(),
            kind,
            required_fields,
            slots: slots.iter().map(|v| v.value.clone()).collect(),
            join_scope: join_scope.map(|v| v.value.clone()),
            count_thresholds: counts,
            source_groups: source_groups.unwrap_or_default(),
            order_lane_id,
            order_expected_groups: order_expected_groups.unwrap_or_default(),
            abc_occurrence_anchor,
            abc_facets: abc_facets
                .unwrap_or_default()
                .iter()
                .map(|v| v.value.clone())
                .collect(),
        }))
    }
    #[staticmethod]
    fn from_wire(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        // Explicit serialized diagnostic import, never used for plan queries.
        Ok(Self::owned(
            serde_json::from_value(crate::python_runtime_buckets::model_value(value)?)
                .map_err(error)?,
        ))
    }
    fn __eq__(&self, other: &Self) -> bool {
        self.value() == other.value()
    }
    fn __ne__(&self, other: &Self) -> bool {
        self.value() != other.value()
    }
    #[getter]
    fn port(&self) -> PythonActivationPort {
        PythonActivationPort {
            value: self.value().port.clone(),
        }
    }
    #[getter]
    fn kind(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        kind(py, self.value().kind)
    }
    #[getter]
    fn required_fields(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        frozen(py, &self.value().required_fields)
    }
    #[getter]
    fn slots(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        tuple_values(
            py,
            self.value()
                .slots
                .iter()
                .cloned()
                .map(|value| PythonSlotPlan { value }),
        )
    }
    #[getter]
    fn join_scope(&self) -> Option<PythonJoinScope> {
        self.value()
            .join_scope
            .clone()
            .map(|value| PythonJoinScope { value })
    }
    #[getter]
    fn count_thresholds(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        thresholds(py, &self.value().count_thresholds)
    }
    #[getter]
    fn source_groups(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        strings(py, &self.value().source_groups)
    }
    #[getter]
    fn order_lane_id(&self) -> Option<&str> {
        self.value().order_lane_id.as_deref()
    }
    #[getter]
    fn order_expected_groups(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        strings(py, &self.value().order_expected_groups)
    }
    #[getter]
    fn abc_occurrence_anchor(&self) -> Option<&str> {
        self.value().abc_occurrence_anchor.as_deref()
    }
    #[getter]
    fn abc_facets(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        tuple_values(
            py,
            self.value()
                .abc_facets
                .iter()
                .cloned()
                .map(|value| PythonABCFacetPlan { value }),
        )
    }
    fn slot(&self, slot_id: &str) -> PyResult<PythonSlotPlan> {
        Ok(PythonSlotPlan {
            value: self
                .value()
                .slot(slot_id)
                .map_err(|e| PyKeyError::new_err(e.to_string()))?
                .clone(),
        })
    }
}

pub(crate) fn group_from_python(value: &Bound<'_, PyAny>) -> PyResult<GroupPlan> {
    Ok(value
        .extract::<PyRef<'_, PythonGroupPlan>>()?
        .value()
        .clone())
}

/// Typed collection queries retain native graph values and do not deserialize
/// Python dataclasses when a caller passes a group to a native reducer.
pub(crate) fn query(
    owner: &PythonCompiledGraph,
    py: Python<'_>,
    operation: &str,
    node: Option<&str>,
    group: Option<&str>,
    slot: Option<&str>,
) -> PyResult<Option<Py<PyAny>>> {
    let plan = &owner.plan;
    let node = || node.ok_or_else(|| error(format!("{operation} requires node")));
    let group = || group.ok_or_else(|| error(format!("{operation} requires group")));
    let value = match operation {
        "nodes" => frozen(py, &plan.nodes())?,
        "direct_predecessors" => frozen(
            py,
            &plan
                .direct_predecessors(node()?, group()?)
                .map_err(runtime_error)?,
        )?,
        "dst_input_keys" => frozen(
            py,
            plan.dst_input_keys(node()?, group()?)
                .map_err(runtime_error)?,
        )?,
        "slot_required_fields" => {
            let out = PyDict::new(py);
            for (key, values) in plan
                .slot_required_fields(node()?, group()?)
                .map_err(runtime_error)?
            {
                out.set_item(key, frozen(py, &values)?)?;
            }
            out.into_any().unbind()
        }
        "sccs" => {
            let values = plan
                .sccs
                .iter()
                .map(|v| frozen(py, v))
                .collect::<PyResult<Vec<_>>>()?;
            PyTuple::new(py, values)?.into_any().unbind()
        }
        "component_of" => {
            let out = PyDict::new(py);
            for (key, value) in &plan.component_of {
                out.set_item(key, value)?;
            }
            out.into_any().unbind()
        }
        "condensation_successors" | "condensation_predecessors" => {
            let out = PyDict::new(py);
            let values = if operation == "condensation_successors" {
                &plan.condensation_successors
            } else {
                &plan.condensation_predecessors
            };
            for (key, value) in values {
                out.set_item(key, PyFrozenSet::new(py, value)?)?;
            }
            out.into_any().unbind()
        }
        "or_groups" => plan.or_groups(node()?).into_py_any(py)?,
        "has_bucket" => plan
            .has_bucket(node()?, group()?)
            .map_err(runtime_error)?
            .into_py_any(py)?,
        "is_join" => plan
            .is_join(node()?, group()?)
            .map_err(runtime_error)?
            .into_py_any(py)?,
        "is_abc_merge_node" => plan.is_abc_merge_node(node()?).into_py_any(py)?,
        "is_slb" => plan.is_slb(node()?).into_py_any(py)?,
        "gc_sink_kind" => plan.gc_sink_kind(node()?, group()?).into_py_any(py)?,
        "batching_strategy" => plan.batching_strategy(node()?).into_py_any(py)?,
        "name_map_pairs" => plan.name_map_pairs(node()?).into_py_any(py)?,
        "validate_static_plan" => {
            crate::graph::compiler::validate_static_plan(plan).into_py_any(py)?
        }
        "slots" | "input_name_map" | "input_devices" | "output_name_map" => {
            let values = match operation {
                "slots" => plan.slots(node()?, group()?).map_err(runtime_error)?,
                "input_name_map" => plan.input_name_map(node()?),
                "input_devices" => plan.input_devices(node()?, group()?),
                _ => plan.output_name_map(node()?),
            };
            let out = PyDict::new(py);
            for (key, value) in values {
                out.set_item(key, value)?;
            }
            out.into_any().unbind()
        }
        "group_plan" => Py::new(
            py,
            PythonGroupPlan::from_plan(plan.clone(), node()?, group()?)?,
        )?
        .into_any(),
        "group_kind" => kind(
            py,
            plan.group_kind(node()?, group()?).map_err(runtime_error)?,
        )?,
        "join_scope_for" => match plan
            .join_scope_for(node()?, group()?)
            .map_err(runtime_error)?
        {
            Some(v) => Py::new(py, PythonJoinScope { value: v.clone() })?.into_any(),
            None => py.None(),
        },
        "route_matcher" => Py::new(
            py,
            PythonRouteMatcher {
                value: plan
                    .route_matcher(
                        node()?,
                        group()?,
                        slot.ok_or_else(|| error("route_matcher requires slot"))?,
                    )
                    .map_err(runtime_error)?
                    .clone(),
            },
        )?
        .into_any(),
        "ports" => {
            let out = PyDict::new(py);
            for (key, value) in &plan.ports {
                out.set_item(
                    key,
                    Py::new(
                        py,
                        PythonActivationPort {
                            value: value.clone(),
                        },
                    )?,
                )?;
            }
            out.into_any().unbind()
        }
        "groups" => {
            let out = PyDict::new(py);
            for key in plan.groups.keys() {
                out.set_item(
                    key,
                    Py::new(
                        py,
                        PythonGroupPlan::from_plan(plan.clone(), &key.0, &key.1)?,
                    )?,
                )?;
            }
            out.into_any().unbind()
        }
        "edges" => {
            let out = PyDict::new(py);
            for (key, value) in &plan.edges {
                out.set_item(
                    key,
                    Py::new(
                        py,
                        PythonDataEdge {
                            value: value.clone(),
                        },
                    )?,
                )?;
            }
            out.into_any().unbind()
        }
        "edges_into" => {
            let out = PyDict::new(py);
            for (key, values) in &plan.edges_into {
                out.set_item(
                    key,
                    tuple_values(
                        py,
                        values.iter().cloned().map(|value| PythonDataEdge { value }),
                    )?,
                )?;
            }
            out.into_any().unbind()
        }
        "edges_out_of" => {
            let out = PyDict::new(py);
            for (key, values) in &plan.edges_out_of {
                out.set_item(
                    key,
                    tuple_values(
                        py,
                        values.iter().cloned().map(|value| PythonDataEdge { value }),
                    )?,
                )?;
            }
            out.into_any().unbind()
        }
        "field_count_thresholds" => thresholds(py, &plan.field_count_thresholds(node()?))?,
        "field_dynamic_count" => {
            let out = PyDict::new(py);
            for (field, value) in plan.field_dynamic_count(node()?) {
                let value = match value {
                    serde_json::Value::Array(values) => PyTuple::new(
                        py,
                        values
                            .iter()
                            .map(|value| crate::python_payload::to_py(py, value))
                            .collect::<PyResult<Vec<_>>>()?,
                    )?
                    .into_any()
                    .unbind(),
                    value => crate::python_payload::to_py(py, &value)?,
                };
                out.set_item(field, value)?;
            }
            out.into_any().unbind()
        }
        _ => return Ok(None),
    };
    Ok(Some(value))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonActivationPort>()?;
    module.add_class::<PythonFieldMapping>()?;
    module.add_class::<PythonDataEdge>()?;
    module.add_class::<PythonRouteMatcher>()?;
    module.add_class::<PythonSlotPlan>()?;
    module.add_class::<PythonABCFacetPlan>()?;
    module.add_class::<PythonJoinScope>()?;
    module.add_class::<PythonGroupPlan>()?;
    Ok(())
}

pub(crate) fn declaration_nodes(
    owner: &PythonCompiledGraph,
    py: Python<'_>,
    graph_call: bool,
) -> PyResult<Py<PyAny>> {
    let nodes = if graph_call {
        &owner.plan.graph_call_nodes
    } else {
        &owner.plan.interface_nodes
    };
    let out = PyDict::new(py);
    for (key, node) in nodes {
        let value = if graph_call {
            Py::new(
                py,
                crate::python_graph_collection::values::PythonGraphCallNode::from_core(
                    py,
                    node.clone(),
                ),
            )?
            .into_any()
        } else {
            Py::new(
                py,
                crate::python_graph_collection::values::PythonInterfaceNode::from_core(
                    py,
                    node.clone(),
                ),
            )?
            .into_any()
        };
        out.set_item(key, value)?;
    }
    Ok(out.into_any().unbind())
}
