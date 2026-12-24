//! Language-neutral form of the graph parser's structured result.
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::{Number, Value};
use std::collections::BTreeSet;

fn auto_device() -> String {
    "auto".into()
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dependency {
    pub source: String,
    #[serde(default)]
    pub source_output: Option<String>,
    #[serde(default)]
    pub local_name: Option<String>,
    #[serde(default = "auto_device")]
    pub device: String,
}
impl Dependency {
    pub fn new(
        source: impl Into<String>,
        output: impl Into<String>,
        local: impl Into<String>,
    ) -> Self {
        Self {
            source: source.into(),
            source_output: Some(output.into()),
            local_name: Some(local.into()),
            device: auto_device(),
        }
    }
    pub fn external(local: impl Into<String>) -> Self {
        let local = local.into();
        Self {
            source: format!("Placeholder(name=\"{local}\")"),
            source_output: None,
            local_name: Some(local),
            device: auto_device(),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StrategyInfo {
    pub name: String,
    #[serde(default)]
    pub details: IndexMap<String, Value>,
}

/// Interface and graph-call records share the compilation input fields. Their
/// membership in the graph's two ordered inventories distinguishes node kind.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Node {
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub interface_name: String,
    #[serde(default)]
    pub call_name: String,
    #[serde(default)]
    pub inputs_or: Vec<Vec<Dependency>>,
    #[serde(default)]
    pub wait_outputs_or: Vec<Vec<Dependency>>,
    #[serde(default)]
    pub finish_flags_or: Vec<Vec<Dependency>>,
    #[serde(default)]
    pub outputs: IndexMap<usize, (String, Vec<String>)>,
    #[serde(default)]
    pub global_parameters: Vec<Value>,
    #[serde(default)]
    pub batching_strategy: Option<StrategyInfo>,
    #[serde(default)]
    pub load_balance: Option<StrategyInfo>,
    #[serde(default)]
    pub diamond_sources: Vec<Value>,
    #[serde(default)]
    pub input_name_map: IndexMap<String, String>,
    #[serde(default)]
    pub output_name_map: IndexMap<String, String>,
    #[serde(default)]
    pub wait_output_name_map: IndexMap<String, String>,
    #[serde(default)]
    pub finish_flag_name_map: IndexMap<String, String>,
    #[serde(default)]
    pub name_map_pairs: Vec<String>,
    /// Integer, dependency/placeholder object, or recursively nested list.
    #[serde(default)]
    pub activate_by_count: IndexMap<String, Value>,
    #[serde(default)]
    pub passthrough_keys: IndexMap<String, IndexMap<String, Value>>,
    #[serde(default)]
    pub config: IndexMap<String, Value>,
}
impl Node {
    pub fn interface(
        role: impl Into<String>,
        name: impl Into<String>,
        inputs_or: Vec<Vec<Dependency>>,
    ) -> Self {
        Self {
            role: role.into(),
            interface_name: name.into(),
            inputs_or,
            ..Self::default()
        }
    }
    pub fn graph_call(
        role: impl Into<String>,
        name: impl Into<String>,
        inputs_or: Vec<Vec<Dependency>>,
    ) -> Self {
        Self {
            role: role.into(),
            call_name: name.into(),
            inputs_or,
            ..Self::default()
        }
    }
    pub fn full_name(&self) -> String {
        if self.interface_name.is_empty() {
            format!("{}.graph_call.{}", self.role, self.call_name)
        } else {
            format!("{}.interface.{}", self.role, self.interface_name)
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StructuredGraph {
    #[serde(default)]
    pub roles: Vec<String>,
    #[serde(default)]
    pub interface_nodes: IndexMap<String, Node>,
    #[serde(default)]
    pub graph_call_nodes: IndexMap<String, Node>,
    #[serde(default)]
    pub all_nodes: Vec<Node>,
    #[serde(default)]
    pub global_parameters: Vec<Value>,
    #[serde(default)]
    pub role_launch_orders: IndexMap<String, Number>,
    #[serde(default)]
    pub role_needs_kv_pool_barrier: IndexMap<String, bool>,
    #[serde(default)]
    pub ref_role_names: BTreeSet<String>,
    #[serde(default)]
    pub ref_global_parameter_names: BTreeSet<String>,
}
impl StructuredGraph {
    pub fn add_interface(&mut self, node: Node) {
        self.all_nodes.push(node.clone());
        self.interface_nodes.insert(node.full_name(), node);
    }
    pub fn add_graph_call(&mut self, node: Node) {
        self.all_nodes.push(node.clone());
        self.graph_call_nodes.insert(node.full_name(), node);
    }
    pub fn nodes(&self) -> IndexMap<String, &Node> {
        let mut nodes: IndexMap<_, _> = self
            .interface_nodes
            .iter()
            .map(|(key, value)| (key.clone(), value))
            .collect();
        nodes.extend(
            self.graph_call_nodes
                .iter()
                .map(|(key, value)| (key.clone(), value)),
        );
        nodes
    }
}
