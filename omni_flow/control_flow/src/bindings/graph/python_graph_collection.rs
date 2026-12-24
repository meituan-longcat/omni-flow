//! Native cross-graph assembly and startup metadata, with structured SDK inputs.
use omni_native_runtime::bindings::python::PythonBoundary as _;
#[path = "python_graph_values.rs"]
pub(crate) mod values;
use crate::graph::collection;
use crate::graph::model::StructuredGraph;
use crate::graph::parser::{build_structured_graph, RecordedGraph};
use indexmap::IndexMap;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;

/// Derived metadata shares the immutable compilation boundary. Mutable parser
/// queries deliberately continue through graph_collection below.
#[pyclass(
    name = "RoleGraphMetadata",
    module = "omni_flow.control_flow._native"
)]
struct PythonRoleGraphMetadata {
    bound: collection::BoundGlobalParameters,
    reachable: BTreeMap<(String, String), Vec<(Vec<String>, Vec<String>)>>,
}

#[pymethods]
impl PythonRoleGraphMetadata {
    #[staticmethod]
    fn from_plans(py: Python<'_>, role: &str, plans: &Bound<'_, PyDict>) -> PyResult<Option<Self>> {
        let mut graphs = IndexMap::new();
        for (gid, value) in plans.iter() {
            let plan = value.extract::<PyRef<'_, crate::python::PythonCompiledGraph>>()?;
            let Some(graph) = plan.source_graph.as_ref() else {
                // Compiled JSON lacks top-level definitions: callers must query
                // their actual parser rather than infer definitions from nodes.
                return Ok(None);
            };
            graphs.insert(gid.extract::<String>()?, graph.clone());
        }
        py.without_gil(|| {
            let graphs = graphs
                .into_iter()
                .map(|(gid, graph)| (gid, (*graph).clone()))
                .collect::<IndexMap<_, _>>();
            let bound = collection::bound_global_parameters(&graphs, role)
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            let mut reachable = BTreeMap::new();
            for (gid, graph) in &graphs {
                for node in graph.nodes().values().filter(|node| node.role == role) {
                    let interface = if node.interface_name.is_empty() {
                        &node.call_name
                    } else {
                        &node.interface_name
                    };
                    reachable
                        .entry((gid.clone(), interface.clone()))
                        .or_insert_with(|| {
                            collection::reachable_global_param_groups(graph, role, interface)
                        });
                }
            }
            Ok(Some(Self { bound, reachable }))
        })
    }

    fn bound_global_parameters(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::python_payload::to_py(py, &encode(&self.bound)?)
    }

    fn reachable_global_param_groups(
        &self,
        py: Python<'_>,
        gid: &str,
        interface: &str,
    ) -> PyResult<Py<PyAny>> {
        let groups = self.reachable.get(&(gid.into(), interface.into()));
        crate::python_payload::to_py(py, &encode(&groups.cloned().unwrap_or_default())?)
    }
}

fn decode<T: DeserializeOwned>(value: Value) -> PyResult<T> {
    serde_json::from_value(value).map_err(|error| PyValueError::new_err(error.to_string()))
}
fn encode<T: Serialize>(value: &T) -> PyResult<Value> {
    serde_json::to_value(value).map_err(|error| PyValueError::new_err(error.to_string()))
}
fn graph(value: Value) -> PyResult<StructuredGraph> {
    if value.get("all_nodes").is_some() {
        decode(value)
    } else {
        let recorded: RecordedGraph = decode(value)?;
        build_structured_graph(&recorded).map_err(|error| PyValueError::new_err(error.to_string()))
    }
}
fn graph_object(value: &Bound<'_, PyAny>) -> PyResult<StructuredGraph> {
    if let Ok(plan) = value.extract::<PyRef<crate::python::PythonCompiledGraph>>() {
        return plan.source_graph.as_ref().map(|graph|(**graph).clone())
            .ok_or_else(||PyValueError::new_err("resource admission requires the source graph definitions"));
    }
    if let Ok(owner) = value.extract::<PyRef<values::PythonGraph>>() {
        return Ok((*owner.snapshot(value.py())?).clone());
    }
    graph(crate::python_runtime_buckets::graph_value(value)?)
}
pub(crate) fn graph_objects(value: &Bound<'_, PyAny>) -> PyResult<IndexMap<String, StructuredGraph>> {
    value
        .downcast::<PyDict>()?
        .iter()
        .map(|(name, value)| Ok((name.extract()?, graph_object(&value)?)))
        .collect()
}
fn required<'py>(input: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    input.get_item(name)
}
#[pyfunction]
pub fn graph_collection(
    py: Python<'_>,
    operation: &str,
    input: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    // Snapshot native owners directly. No graph -> Python dict -> graph round trip.
    let typed_result: Option<Value> = match operation {
        "parser_query" => {
            let graph = graph_object(&required(input, "graph")?)?;
            let operation: String = required(input, "operation")?.extract()?;
            let role: String = required(input, "role")?.extract()?;
            let interface: String = required(input, "interface")?.extract()?;
            let args = PyDict::new(py);
            for (name, value) in input.downcast::<PyDict>()? {
                if name.extract::<String>()? != "graph" {
                    args.set_item(name, value)?;
                }
            }
            let args = crate::python_runtime_buckets::graph_value(args.as_any())?;
            Some(
                py.without_gil(|| {
                    crate::graph::queries::parser_query(
                        &graph, &operation, &role, &interface, &args,
                    )
                })
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            )
        }

        "bound_global_parameters" => {
            let graphs = graph_objects(&required(input, "graphs")?)?;
            let role: String = required(input, "role")?.extract()?;
            Some(
                py.without_gil(|| collection::bound_global_parameters(&graphs, &role))
                    .map_err(|e| PyValueError::new_err(e.to_string()))
                    .and_then(|v| encode(&v))?,
            )
        }
        "merge_role_flags" | "validate_graphs" | "build_name_to_gid" => {
            let graphs = graph_objects(input)?;
            Some(py.without_gil(|| {
                match operation {
                    "merge_role_flags" => collection::merge_role_flags(&graphs)
                        .map_err(|e| PyValueError::new_err(e.to_string()))
                        .and_then(|v| encode(&v)),
                    "validate_graphs" => collection::validate_graphs(&graphs)
                        .map_err(|e| PyValueError::new_err(e.to_string()))
                        .map(|_| Value::Null),
                    _ => encode(&collection::build_name_to_gid(&graphs)),
                }
            })?)
        }
        "derive_graph_id" => {
            let graph = graph_object(&required(input, "graph")?)?;
            let path: String = required(input, "path")?.extract()?;
            Some(encode(&collection::derive_graph_id(&graph, &path))?)
        }
        "extract_role_flags" => Some(encode(&collection::extract_role_flags(&graph_object(
            input,
        )?))?),
        "reachable_global_param_groups" | "reachable_nodes_for_graph_call" => {
            let graph = graph_object(&required(input, "graph")?)?;
            let role: String = required(input, "role")?.extract()?;
            let interface: String = required(input, "interface")?.extract()?;
            Some(py.without_gil(|| {
                if operation == "reachable_global_param_groups" {
                    encode(&collection::reachable_global_param_groups(
                        &graph, &role, &interface,
                    ))
                } else {
                    encode(&collection::reachable_nodes_for_graph_call(
                        &graph, &role, &interface,
                    ))
                }
            })?)
        }
        "assemble_graphs" => {
            let paths = required(input, "graphs")?
                .try_iter()?
                .map(|entry| {
                    let entry = entry?;
                    Ok((
                        entry.get_item(0)?.extract::<String>()?,
                        graph_object(&entry.get_item(1)?)?,
                    ))
                })
                .collect::<PyResult<Vec<_>>>()?;
            let label = input
                .downcast::<PyDict>()?
                .get_item("role_label")?
                .map(|v| v.extract::<String>())
                .transpose()?
                .unwrap_or_else(|| "RoleImpl".into());
            let graphs = py
                .without_gil(|| collection::assemble_graphs(paths, &label))
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            let result = PyDict::new(py);
            for (name, graph) in graphs {
                result.set_item(
                    name,
                    Py::new(py, values::PythonGraph::from_core(py, graph))?,
                )?;
            }
            return Ok(result.into_any().unbind());
        }
        _ => None,
    };
    if let Some(result) = typed_result {
        return crate::python_payload::to_py(py, &result);
    }
    let input = crate::python_runtime_buckets::graph_value(input)?;
    let result = py.without_gil(|| match operation {
        "normalize_load_balance" => {
            let info = if let Some(value) = input.as_object() {
                Some(crate::graph::model::StrategyInfo {
                    name: value
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .into(),
                    details: value
                        .get("details")
                        .filter(|details| details.is_object())
                        .cloned()
                        .map(decode)
                        .transpose()?
                        .unwrap_or_default(),
                })
            } else {
                None
            };
            encode(&crate::graph::queries::load_balance(info.as_ref()))
        }
        "load_balance_needs_sequential" => encode(
            &input
                .get("details")
                .and_then(|details| details.get("keep_sequential_order"))
                .is_some_and(crate::observability::config::value_truthy),
        ),
        _ => Err(PyValueError::new_err(format!(
            "unknown graph collection operation {operation}"
        ))),
    })?;
    crate::python_payload::to_py(py, &result)
}
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    values::register(module)?;
    module.add_class::<PythonRoleGraphMetadata>()?;
    module.add_function(wrap_pyfunction!(graph_collection, module)?)
}
