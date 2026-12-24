//! Native resolution of language-neutral DSL call records.
use super::compiler::{dependency_source, CompileError};
use super::model::{Dependency, Node, StrategyInfo, StructuredGraph};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::{json, Number, Value};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RecordedGraph {
    /// v1 defaulted unspecified inputs to CPU; v2 preserves their placement.
    /// Unversioned historical records retain v1 semantics.
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub record_version: Option<u32>,
    #[serde(default)]
    pub roles: Vec<RoleRecord>,
    #[serde(default)]
    pub global_parameters: Vec<Value>,
    #[serde(default)]
    pub declared_roles: Vec<String>,
    #[serde(default)]
    pub declared_global_parameters: Vec<String>,
    #[serde(default)]
    pub bindings: IndexMap<String, Value>,
    #[serde(default)]
    pub output_names: IndexMap<String, IndexMap<usize, String>>,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RoleRecord {
    pub name: String,
    #[serde(default)]
    pub identity: String,
    #[serde(default)]
    pub is_ref: bool,
    #[serde(default)]
    pub launch_order: Option<Number>,
    #[serde(default)]
    pub needs_kv_pool_barrier: bool,
    #[serde(default)]
    pub calls: Vec<CallRecord>,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CallRecord {
    pub call_id: String,
    pub method: String,
    #[serde(default)]
    pub output_num: usize,
    #[serde(default)]
    pub output_names: Vec<Option<String>>,
    #[serde(default)]
    pub kwargs: IndexMap<String, Value>,
    #[serde(default)]
    pub arg_names: IndexMap<String, Value>,
}
#[derive(Clone)]
struct CallInfo<'a> {
    role: &'a str,
    call: &'a CallRecord,
}
impl CallInfo<'_> {
    fn is_graph_call(&self) -> bool {
        self.call.method == "_graph_call"
    }
    fn full_name(&self) -> String {
        if self.is_graph_call() {
            format!(
                "{}.graph_call.{}",
                self.role,
                self.call
                    .kwargs
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
            )
        } else {
            format!("{}.interface.{}", self.role, self.call.method)
        }
    }
}
fn kind(value: &Value) -> &str {
    value.get("kind").and_then(Value::as_str).unwrap_or("")
}
fn identity(value: &Value) -> &str {
    value.get("identity").and_then(Value::as_str).unwrap_or("")
}
fn array(value: Option<&Value>) -> &[Value] {
    value
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}
fn unwrap_attribute<'a>(value: &'a Value, default_device:&str) -> (&'a Value, String) {
    if kind(value) == "attribute" {
        (
            value.get("value").unwrap_or(&Value::Null),
            value
                .get("device")
                .and_then(Value::as_str)
                .unwrap_or(default_device)
                .into(),
        )
    } else {
        (value, default_device.into())
    }
}
fn groups<'a>(
    call: &'a CallRecord,
    single: &str,
    alternatives: &str,
) -> Vec<Vec<(&'a Value, Option<&'a str>)>> {
    let mut groups = Vec::new();
    if let Some(values) = call.kwargs.get(single) {
        let names = array(call.arg_names.get(single));
        groups.push(
            array(Some(values))
                .iter()
                .enumerate()
                .map(|(index, value)| (value, names.get(index).and_then(Value::as_str)))
                .collect(),
        );
    }
    let group_names = array(call.arg_names.get(alternatives));
    for (group_index, values) in array(call.kwargs.get(alternatives)).iter().enumerate() {
        let names = array(group_names.get(group_index));
        groups.push(
            array(Some(values))
                .iter()
                .enumerate()
                .map(|(index, value)| (value, names.get(index).and_then(Value::as_str)))
                .collect(),
        );
    }
    groups
}
struct Resolver<'a> {
    records: &'a RecordedGraph,
    default_device: &'static str,
    calls: IndexMap<String, CallInfo<'a>>,
    variables: BTreeMap<String, String>,
    output_names: IndexMap<String, IndexMap<usize, String>>,
    consumers: IndexMap<String, IndexMap<usize, Vec<String>>>,
}
impl Resolver<'_> {
    fn resolve_name(&mut self, item: &Value, hint: Option<&str>, graph_input: bool) -> String {
        if kind(item) == "output" {
            let id = identity(item);
            let mut variable = self.variables.get(id).cloned().unwrap_or_default();
            if variable.is_empty() {
                if let (Some(call_id), Some(index)) = (
                    item.get("call_id").and_then(Value::as_str),
                    item.get("output_index").and_then(Value::as_u64),
                ) {
                    if let Some(name) = self
                        .output_names
                        .get(call_id)
                        .and_then(|names| names.get(&(index as usize)))
                        .filter(|name| !name.is_empty())
                    {
                        variable = name.clone();
                        self.variables.insert(id.into(), variable.clone());
                    }
                }
            }
            if variable.is_empty() {
                if let Some(name) = hint.filter(|name| !name.is_empty()) {
                    variable = name.into();
                    self.variables.insert(id.into(), variable.clone());
                    if let (Some(call), Some(index)) = (
                        item.get("call_id").and_then(Value::as_str),
                        item.get("output_index").and_then(Value::as_u64),
                    ) {
                        self.output_names
                            .entry(call.into())
                            .or_default()
                            .insert(index as usize, variable.clone());
                    }
                }
            }
            let call_id = item.get("call_id").and_then(Value::as_str).unwrap_or("");
            let producer = if let Some(call) = self.calls.get(call_id) {
                call.full_name()
            } else {
                let role = item
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("Unknown");
                let method = item.get("method").and_then(Value::as_str).unwrap_or("");
                if method.is_empty() {
                    role.into()
                } else {
                    format!("{role}.{method}")
                }
            };
            return if variable.is_empty() {
                producer
            } else {
                format!("{producer}.{variable}")
            };
        }
        if kind(item) != "placeholder" {
            return python_str(item);
        }
        let variable = self
            .variables
            .get(identity(item))
            .cloned()
            .unwrap_or_else(|| {
                item.get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("Placeholder")
                    .into()
            });
        if variable == "Placeholder" {
            if let Some(hint) = hint.filter(|hint| !hint.is_empty()) {
                if graph_input {
                    return format!("Placeholder(name=\"{hint}\")");
                }
                if let Some(target) = self
                    .records
                    .bindings
                    .get(hint)
                    .filter(|target| kind(target) == "output")
                {
                    return self.resolve_name(target, None, false);
                }
            }
        }
        // A placeholder written back to a producer output resolves to that
        // producer, except at graph-call inputs where it remains external.
        for (call_id, names) in &self.output_names {
            if names.values().any(|name| name == &variable) {
                if let Some(producer) = self.calls.get(call_id) {
                    return if graph_input {
                        format!("Placeholder(name=\"{variable}\")")
                    } else {
                        format!("{}.{variable}", producer.full_name())
                    };
                }
                return variable;
            }
        }
        if graph_input {
            return format!("Placeholder(name=\"{variable}\")");
        }
        for call in self.calls.values() {
            if !call.is_graph_call() {
                continue;
            }
            let values = groups(call.call, "inputs", "inputs_or");
            if values.iter().flatten().any(|(value, _)| {
                let (value, _) = unwrap_attribute(value,self.default_device);
                identity(value) == identity(item)
                    || self
                        .variables
                        .get(identity(value))
                        .map(|name| name == &variable)
                        .unwrap_or(false)
            }) {
                return format!("{}.{variable}", call.full_name());
            }
        }
        variable
    }
    fn resolve_groups(
        &mut self,
        consumer: &str,
        groups: Vec<Vec<(&Value, Option<&str>)>>,
        graph_input: bool,
    ) -> Vec<Vec<Dependency>> {
        groups
            .into_iter()
            .map(|group| {
                group
                    .into_iter()
                    .map(|(value, hint)| {
                        let (raw, device) = unwrap_attribute(value,self.default_device);
                        let item = if kind(raw) == "placeholder" && !graph_input {
                            hint.and_then(|hint| self.records.bindings.get(hint))
                                .filter(|item| kind(item) == "output")
                                .unwrap_or(raw)
                        } else {
                            raw
                        };
                        let name = self.resolve_name(item, hint, graph_input);
                        let mut source = "unknown".to_string();
                        let mut source_output = None;
                        if kind(item) == "output" {
                            let call_id = item.get("call_id").and_then(Value::as_str).unwrap_or("");
                            if let Some(producer) = self.calls.get(call_id) {
                                source = producer.full_name();
                                let index =
                                    item.get("output_index")
                                        .and_then(Value::as_u64)
                                        .unwrap_or(0) as usize;
                                self.consumers
                                    .entry(call_id.into())
                                    .or_default()
                                    .entry(index)
                                    .or_default()
                                    .push(consumer.into());
                                source_output = Some(
                                    self.output_names
                                        .get(call_id)
                                        .and_then(|names| names.get(&index))
                                        .filter(|name| !name.is_empty())
                                        .cloned()
                                        .unwrap_or_else(|| format!("Output_{index}")),
                                );
                            }
                        } else {
                            source = if kind(item) == "placeholder" {
                                name.clone()
                            } else {
                                python_str(item)
                            };
                        }
                        Dependency {
                            source,
                            source_output,
                            local_name: Some(name),
                            device,
                        }
                    })
                    .collect()
            })
            .collect()
    }
}
fn python_str(value: &Value) -> String {
    match value {
        Value::String(value) => value.clone(),
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        _ => value.to_string(),
    }
}
fn metadata<T: serde::de::DeserializeOwned + Default>(
    kwargs: &IndexMap<String, Value>,
    key: &str,
) -> std::result::Result<T, CompileError> {
    match kwargs.get(key).filter(|value| !value.is_null()) {
        Some(value) => serde_json::from_value(value.clone())
            .map_err(|error| CompileError::Graph(format!("invalid {key}: {error}"))),
        None => Ok(T::default()),
    }
}
fn resolve_count(value: &Value, name: Option<&Value>) -> Option<Value> {
    if let Value::Number(number) = value {
        let repr = number.to_string();
        if repr
            .strip_prefix('-')
            .unwrap_or(&repr)
            .bytes()
            .all(|byte| byte.is_ascii_digit())
        {
            return Some(value.clone());
        }
    }
    if let Value::Array(values) = value {
        let names = array(name);
        return Some(Value::Array(
            values
                .iter()
                .enumerate()
                .filter_map(|(index, value)| resolve_count(value, names.get(index)))
                .collect(),
        ));
    }
    name.filter(|name| !name.is_null()).and_then(Value::as_str).filter(|name| !name.is_empty()).map(|name| json!({"source":"activate_by_count","source_output":null,"local_name":name,"device":"cpu"}))
}
pub fn build_structured_graph(
    records: &RecordedGraph,
) -> std::result::Result<StructuredGraph, CompileError> {
    let default_device=match records.record_version.unwrap_or(1) {
        1=>"cpu",2=>"auto",
        version=>return Err(CompileError::Graph(format!("unsupported graph record version {version}"))),
    };
    let declared_roles: BTreeSet<_> = records.declared_roles.iter().collect();
    let declared_parameters: BTreeSet<_> = records.declared_global_parameters.iter().collect();
    let missing_roles: BTreeSet<_> = records
        .roles
        .iter()
        .filter(|role| !role.calls.is_empty() && !declared_roles.contains(&role.name))
        .map(|role| role.name.clone())
        .collect();
    let mut missing_parameters = BTreeSet::new();
    for role in &records.roles {
        for call in &role.calls {
            for value in array(call.kwargs.get("global_parameters")) {
                if kind(value) == "global_parameter" {
                    let name = value.get("name").and_then(Value::as_str).unwrap_or("");
                    if !declared_parameters.contains(&name.to_string()) {
                        missing_parameters.insert(name.to_string());
                    }
                }
            }
        }
    }
    if !missing_roles.is_empty() || !missing_parameters.is_empty() {
        return Err(CompileError::Graph(format!("Graph definition is incomplete: Role(s) used in the graph but missing from Graph(roles=...): {missing_roles:?}; GlobalParameters used in the graph but missing from Graph(global_parameters=...): {missing_parameters:?}")));
    }
    let mut graph = StructuredGraph {
        roles: records.declared_roles.clone(),
        ..StructuredGraph::default()
    };
    let mut calls = IndexMap::new();
    for declared in &records.declared_roles {
        let role = records
            .roles
            .iter()
            .find(|role| &role.name == declared)
            .ok_or_else(|| {
                CompileError::Graph(format!("declared role {declared:?} has no record"))
            })?;
        if role.is_ref {
            graph.ref_role_names.insert(role.name.clone());
        } else {
            graph.role_launch_orders.insert(
                role.name.clone(),
                role.launch_order.clone().unwrap_or_else(|| 0.into()),
            );
            graph
                .role_needs_kv_pool_barrier
                .insert(role.name.clone(), role.needs_kv_pool_barrier);
        }
        for call in &role.calls {
            calls.insert(
                call.call_id.clone(),
                CallInfo {
                    role: &role.name,
                    call,
                },
            );
        }
    }
    for name in &records.declared_global_parameters {
        let parameter = records
            .global_parameters
            .iter()
            .find(|parameter| parameter.get("name").and_then(Value::as_str) == Some(name))
            .ok_or_else(|| {
                CompileError::Graph(format!("declared global parameter {name:?} has no record"))
            })?;
        let params = parameter.get("params").cloned().unwrap_or(Value::Null);
        if params
            .get("is_ref")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            graph.ref_global_parameter_names.insert(
                params
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or(name)
                    .into(),
            );
        }
        graph
            .global_parameters
            .push(json!({"name":name,"params":params}));
    }
    let variables = records
        .bindings
        .iter()
        .filter(|(_, value)| !identity(value).is_empty())
        .map(|(name, value)| (identity(value).into(), name.clone()))
        .collect();
    let mut output_names = records.output_names.clone();
    for (call_id, info) in &calls {
        if !info.call.output_names.is_empty() {
            let entry = output_names.entry(call_id.clone()).or_default();
            for (index, maybe_name) in info.call.output_names.iter().enumerate() {
                if let Some(name) = maybe_name.as_deref().filter(|name| !name.is_empty()) {
                    entry.entry(index).or_insert_with(|| name.to_owned());
                }
            }
        }
    }
    let mut resolver = Resolver {
        records,
        default_device,
        calls,
        variables,
        output_names,
        consumers: IndexMap::new(),
    };
    let call_order: Vec<_> = resolver.calls.keys().cloned().collect();
    // Resolve every dependency first, so names recovered at late consumption
    // sites are available when earlier producer output inventories are built.
    let mut resolved = IndexMap::<String, Node>::new();
    for call_id in &call_order {
        let info = resolver.calls[call_id].clone();
        let consumer = info.full_name();
        let call = info.call;
        let inputs = resolver.resolve_groups(
            &consumer,
            groups(call, "inputs", "inputs_or"),
            info.is_graph_call(),
        );
        let mut node = if info.is_graph_call() {
            Node::graph_call(
                info.role,
                call.kwargs
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or(""),
                inputs,
            )
        } else {
            Node::interface(info.role, &call.method, inputs)
        };
        if info.is_graph_call() {
            node.wait_outputs_or = resolver.resolve_groups(
                &consumer,
                groups(call, "wait_outputs", "wait_outputs_or"),
                false,
            );
            node.finish_flags_or = resolver.resolve_groups(
                &consumer,
                groups(call, "finish_flags", "finish_flags_or"),
                false,
            );
        }
        resolved.insert(call_id.clone(), node);
    }
    for call_id in call_order {
        let info = resolver.calls[&call_id].clone();
        let kwargs = &info.call.kwargs;
        let mut node = resolved.shift_remove(&call_id).unwrap();
        for index in 0..info.call.output_num {
            let name = resolver
                .output_names
                .get(&call_id)
                .and_then(|names| names.get(&index))
                .cloned()
                .unwrap_or_default();
            let consumers: Vec<_> = resolver
                .consumers
                .get(&call_id)
                .and_then(|outputs| outputs.get(&index))
                .into_iter()
                .flatten()
                .cloned()
                .collect::<indexmap::IndexSet<_>>()
                .into_iter()
                .collect();
            node.outputs.insert(index, (name, consumers));
        }
        node.input_name_map = metadata(kwargs, "input_name_map")?;
        let declared_counts: IndexMap<String, Value> = metadata(kwargs, "activate_by_count")?;
        let count_names = info.call.arg_names.get("activate_by_count");
        node.activate_by_count = declared_counts
            .into_iter()
            .filter_map(|(key, value)| {
                resolve_count(&value, count_names.and_then(|names| names.get(&key)))
                    .map(|value| (key, value))
            })
            .collect();
        if info.is_graph_call() {
            node.wait_output_name_map = metadata(kwargs, "wait_output_name_map")?;
            node.finish_flag_name_map = metadata(kwargs, "finish_flag_name_map")?;
            graph.add_graph_call(node);
        } else {
            node.output_name_map = metadata(kwargs, "output_name_map")?;
            node.name_map_pairs = metadata(kwargs, "name_map_pairs")?;
            node.passthrough_keys = metadata(kwargs, "passthrough_keys")?;
            node.config = metadata(kwargs, "config")?;
            node.batching_strategy = kwargs
                .get("batching_strategy")
                .filter(|value| !value.is_null())
                .map(|value| {
                    serde_json::from_value::<StrategyInfo>(value.clone()).unwrap_or_else(|_| {
                        StrategyInfo {
                            name: python_str(value),
                            ..StrategyInfo::default()
                        }
                    })
                });
            node.load_balance = kwargs
                .get("load_balance")
                .filter(|value| !value.is_null())
                .map(|value| {
                    serde_json::from_value(value.clone()).map_err(|error| {
                        CompileError::Graph(format!("invalid load_balance: {error}"))
                    })
                })
                .transpose()?;
            node.global_parameters = array(kwargs.get("global_parameters"))
                .iter()
                .map(|value| {
                    let name = value.get("name").and_then(Value::as_str).unwrap_or("");
                    let params = records
                        .global_parameters
                        .iter()
                        .find(|parameter| identity(parameter) == identity(value))
                        .and_then(|parameter| parameter.get("params"))
                        .cloned()
                        .unwrap_or(Value::Null);
                    json!({"name":name,"params":params})
                })
                .collect();
            // Repeated interface registration replaces activation inputs and
            // strategies; only the existing metadata unions are retained.
            if let Some(existing) = graph.interface_nodes.get(&node.full_name()) {
                let mut input = existing.input_name_map.clone();
                input.extend(node.input_name_map);
                node.input_name_map = input;
                let mut output = existing.output_name_map.clone();
                output.extend(node.output_name_map);
                node.output_name_map = output;
                let mut pairs = existing.name_map_pairs.clone();
                for pair in node.name_map_pairs {
                    if !pairs.contains(&pair) {
                        pairs.push(pair);
                    }
                }
                node.name_map_pairs = pairs;
                let mut passthrough = existing.passthrough_keys.clone();
                passthrough.extend(node.passthrough_keys);
                node.passthrough_keys = passthrough;
                let mut config = existing.config.clone();
                config.extend(node.config);
                node.config = config;
            }
            graph.add_interface(node);
        }
    }
    // Reachability and static occurrence topology use the normalized compiler.
    // Legacy diamond debug metadata is constructed separately from graph input.
    populate_diamond_metadata(&mut graph);
    Ok(graph)
}

fn populate_diamond_metadata(graph: &mut StructuredGraph) {
    let node_map: IndexMap<_, _> = graph
        .all_nodes
        .iter()
        .map(|node| (node.full_name(), node.clone()))
        .collect();
    let mut edge_inputs = BTreeMap::<(String, String), Vec<(String, String)>>::new();
    let mut edge_type = IndexMap::<(String, String), bool>::new();
    let mut convergence = BTreeSet::new();
    let mut sink_groups = Vec::new();
    for node in &graph.all_nodes {
        let name = node.full_name();
        let groups = node
            .inputs_or
            .iter()
            .enumerate()
            .map(|(index, group)| (format!("input_{index}"), group, false))
            .chain(
                node.wait_outputs_or
                    .iter()
                    .enumerate()
                    .map(|(index, group)| (format!("wait_{index}"), group, true)),
            )
            .chain(
                node.finish_flags_or
                    .iter()
                    .enumerate()
                    .map(|(index, group)| (format!("finish_{index}"), group, true)),
            );
        for (group_id, dependencies, feedback) in groups {
            let mut sources = BTreeSet::new();
            for dependency in dependencies {
                let Some((source, _)) = dependency_source(dependency)
                    .filter(|(source, _)| node_map.contains_key(source))
                else {
                    continue;
                };
                sources.insert(source.clone());
                let output = dependency.source_output.clone().unwrap_or_default();
                let local = dependency
                    .local_name
                    .clone()
                    .filter(|name| !name.is_empty())
                    .unwrap_or_else(|| output.clone());
                let pair = (output, local);
                let edge = (source.clone(), name.clone());
                let inputs = edge_inputs.entry(edge.clone()).or_default();
                if !inputs.contains(&pair) {
                    inputs.push(pair);
                }
                if !feedback || !edge_type.contains_key(&edge) {
                    edge_type.insert(edge, feedback);
                }
            }
            if sources.len() >= 2 {
                convergence.insert(name.clone());
            }
            if !dependencies.is_empty() {
                sink_groups.push((name.clone(), group_id, sources));
            }
        }
    }
    let mut adjacency = BTreeMap::<String, Vec<(String, bool)>>::new();
    for ((source, target), feedback) in edge_type {
        adjacency
            .entry(source)
            .or_default()
            .push((target, feedback));
    }
    let parents: BTreeMap<_, BTreeSet<_>> = node_map
        .iter()
        .map(|(name, node)| {
            (
                name.clone(),
                node.inputs_or
                    .iter()
                    .flatten()
                    .filter_map(dependency_source)
                    .map(|(source, _)| source)
                    .filter(|source| node_map.contains_key(source))
                    .collect(),
            )
        })
        .collect();
    let mut diamonds = IndexMap::<String, Vec<Value>>::new();
    for (sink, group, direct) in sink_groups {
        if direct.len() < 2 {
            continue;
        }
        let mut candidates = direct.clone();
        let mut allowed = direct.clone();
        for source in &direct {
            let mut seen = BTreeSet::from([source.clone()]);
            let mut queue = VecDeque::from([source.clone()]);
            while let Some(current) = queue.pop_front() {
                if convergence.contains(&current) && &current != source {
                    continue;
                }
                for parent in parents.get(&current).into_iter().flatten() {
                    if seen.insert(parent.clone()) {
                        queue.push_back(parent.clone());
                    }
                }
            }
            candidates.extend(seen);
            let mut seen = BTreeSet::from([source.clone()]);
            let mut queue = VecDeque::from([source.clone()]);
            while let Some(current) = queue.pop_front() {
                for parent in parents.get(&current).into_iter().flatten() {
                    if seen.insert(parent.clone()) {
                        queue.push_back(parent.clone());
                        if convergence.contains(parent) {
                            allowed.insert(parent.clone());
                        }
                    }
                }
            }
        }
        for source in candidates {
            let mut queue = VecDeque::from([vec![source.clone()]]);
            let mut seen = BTreeSet::new();
            let mut paths = Vec::new();
            while let Some(path) = queue.pop_front() {
                let current = path.last().unwrap();
                if current == &sink {
                    paths.push(path);
                    continue;
                }
                if path.len() >= 12
                    || (convergence.contains(current)
                        && current != &source
                        && !allowed.contains(current))
                {
                    continue;
                }
                for (next, feedback) in adjacency.get(current).into_iter().flatten() {
                    if (*feedback && next != &sink) || path.contains(next) {
                        continue;
                    }
                    let mut state = path.clone();
                    state.push(next.clone());
                    if seen.insert(state.clone()) {
                        queue.push_back(state);
                    }
                }
            }
            let paths: Vec<_> = paths
                .into_iter()
                .filter(|path| path.len() >= 2 && direct.contains(&path[path.len() - 2]))
                .collect();
            if paths.len() < 2 || !paths.iter().any(|path| path.len() > 2) {
                continue;
            }
            let source_diamonds = diamonds.entry(source.clone()).or_default();
            if source_diamonds
                .iter()
                .any(|diamond| diamond["consumer"] == sink && diamond["or_group_index"] == group)
            {
                continue;
            }
            let path_strings: Vec<_> = paths
                .iter()
                .map(|path| format_diamond_path(path, &group, &edge_inputs))
                .collect();
            let path_nodes: BTreeSet<_> = paths.iter().flatten().cloned().collect();
            let pre_sinks: BTreeSet<_> = paths
                .iter()
                .filter(|path| path.len() > 2)
                .map(|path| path[path.len() - 2].clone())
                .collect();
            source_diamonds.push(json!({"consumer":sink,"or_group_index":group,"paths":path_strings,"nodes_on_path":path_nodes,"indirect_pre_sinks":pre_sinks,"indirect_branch_count":pre_sinks.len(),"note":format!("Diamond: {source} -> {sink} ({group})")}));
        }
    }
    let inventory: BTreeSet<_> = diamonds
        .iter()
        .flat_map(|(source, values)| {
            values.iter().map(move |value| {
                (
                    source.clone(),
                    value["consumer"].as_str().unwrap().to_string(),
                    value["or_group_index"].as_str().unwrap().to_string(),
                )
            })
        })
        .collect();
    for values in diamonds.values_mut() {
        for diamond in values {
            let consumer = diamond["consumer"].as_str().unwrap();
            let group = diamond["or_group_index"].as_str().unwrap();
            let terminal = diamond["indirect_pre_sinks"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|source| {
                    !inventory.contains(&(
                        source.as_str().unwrap().into(),
                        consumer.into(),
                        group.into(),
                    ))
                })
                .count();
            diamond["indirect_branch_count"] = json!(terminal);
        }
    }
    // Python's node_map retains the last call-site object for a repeated name;
    // update exactly that object, and its inventory alias, after diagnostics.
    let last_indices: BTreeMap<_, _> = graph
        .all_nodes
        .iter()
        .enumerate()
        .map(|(index, node)| (node.full_name(), index))
        .collect();
    for (name, values) in diamonds {
        let index = last_indices[&name];
        graph.all_nodes[index].diamond_sources = values;
        if let Some(node) = graph.interface_nodes.get_mut(&name) {
            node.diamond_sources = graph.all_nodes[index].diamond_sources.clone();
        } else if let Some(node) = graph.graph_call_nodes.get_mut(&name) {
            node.diamond_sources = graph.all_nodes[index].diamond_sources.clone();
        }
    }
}

fn format_diamond_path(
    path: &[String],
    group: &str,
    inputs: &BTreeMap<(String, String), Vec<(String, String)>>,
) -> String {
    let mut parts = Vec::new();
    for (index, name) in path.iter().enumerate() {
        if index == path.len() - 1 {
            if path.len() == 2 {
                parts.push(format!("({group}){name}"));
            } else {
                let previous = &path[index - 1];
                let prefix = format!("{previous}.");
                let raw: BTreeSet<_> = inputs
                    .get(&(previous.clone(), name.clone()))
                    .into_iter()
                    .flatten()
                    .map(|(_, local)| local)
                    .filter(|local| !local.is_empty())
                    .collect();
                let keys = raw
                    .into_iter()
                    .map(|key| key.strip_prefix(&prefix).unwrap_or(key))
                    .collect::<Vec<_>>()
                    .join(", ");
                parts.push(if keys.is_empty() {
                    format!("({group}){name}")
                } else {
                    format!("({group}){name} [{keys}]")
                });
            }
        } else {
            let keys = inputs
                .get(&(name.clone(), path[index + 1].clone()))
                .into_iter()
                .flatten()
                .map(|(output, _)| output)
                .filter(|output| !output.is_empty())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
                .join(", ");
            parts.push(if keys.is_empty() {
                name.clone()
            } else {
                format!("{name} [{keys}]")
            });
        }
    }
    parts.join(" -> ")
}

/// Data-forward reachability used by graph-call request admission and GP setup.
pub fn reachable_nodes(graph: &StructuredGraph, root: &str) -> BTreeSet<String> {
    super::topology::reachable_from_inputs(graph, root)
}
