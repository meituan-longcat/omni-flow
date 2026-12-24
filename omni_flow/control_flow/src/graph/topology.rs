//! Existing public legacy topology queries. Execution uses compiled plans;
//! these queries preserve the parser's direct/diamond matching semantics.
use super::model::{Dependency, Node, StructuredGraph};
use indexmap::IndexMap;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

fn nodes(graph: &StructuredGraph) -> IndexMap<String, &Node> {
    graph
        .all_nodes
        .iter()
        .map(|node| (node.full_name(), node))
        .collect()
}
fn source(name: &str, nodes: &IndexMap<String, &Node>) -> Option<String> {
    if name.contains("Placeholder") || name == "unknown" {
        return None;
    }
    let short = name.split('.').take(3).collect::<Vec<_>>().join(".");
    if nodes.contains_key(&short) {
        Some(short)
    } else if nodes.contains_key(name) {
        Some(name.into())
    } else {
        None
    }
}
fn field(dep: &Dependency) -> String {
    dep.source_output
        .as_ref()
        .filter(|name| !name.is_empty())
        .cloned()
        .or_else(|| {
            dep.local_name
                .as_ref()
                .filter(|name| !name.is_empty())
                .map(|name| name.rsplit('.').next().unwrap().into())
        })
        .unwrap_or_else(|| {
            if dep.source.is_empty() {
                "default".into()
            } else {
                dep.source.rsplit('.').next().unwrap().into()
            }
        })
}
fn groups(node: &Node) -> Vec<(String, &Vec<Dependency>)> {
    let mut result = node
        .inputs_or
        .iter()
        .enumerate()
        .map(|(index, group)| (format!("input_{index}"), group))
        .collect::<Vec<_>>();
    if node.interface_name.is_empty() {
        result.extend(
            node.wait_outputs_or
                .iter()
                .enumerate()
                .map(|(index, group)| (format!("wait_{index}"), group)),
        );
        result.extend(
            node.finish_flags_or
                .iter()
                .enumerate()
                .map(|(index, group)| (format!("finish_{index}"), group)),
        );
    }
    result
}
fn matching_group(node: &Node, source_name: &str, key: &str) -> Option<String> {
    groups(node).into_iter().find_map(|(name, group)| {
        group
            .iter()
            .any(|dep| dep.source == source_name && dep.source_output.as_deref() == Some(key))
            .then_some(name)
    })
}
fn bfs_reachable(
    adjacency: &BTreeMap<String, BTreeSet<String>>,
    start: String,
) -> BTreeSet<String> {
    let mut visited = BTreeSet::new();
    let mut pending = VecDeque::from([start]);
    while let Some(name) = pending.pop_front() {
        if !visited.insert(name.clone()) {
            continue;
        }
        pending.extend(adjacency.get(&name).into_iter().flatten().cloned());
    }
    visited
}

/// Data-forward reachability from a single root using compiled `inputs_or` edges.
pub fn reachable_from_inputs(graph: &StructuredGraph, root: &str) -> BTreeSet<String> {
    let mut adjacency = BTreeMap::<String, BTreeSet<String>>::new();
    for (target, node) in graph.nodes() {
        for dependency in node.inputs_or.iter().flatten() {
            if let Some((source, _)) = super::compiler::dependency_source(dependency) {
                adjacency.entry(source).or_default().insert(target.clone());
            }
        }
    }
    bfs_reachable(&adjacency, root.into())
}

/// Combined outputs + inputs_or reachability from a role's graph_call/interface node.
pub fn reachable_for_role_interface(
    graph: &StructuredGraph,
    role: &str,
    interface: &str,
) -> BTreeSet<String> {
    let nodes = graph.nodes();
    let Some(start) = [
        format!("{role}.graph_call.{interface}"),
        format!("{role}.interface.{interface}"),
    ]
    .into_iter()
    .find(|name| nodes.contains_key(name)) else {
        return BTreeSet::new();
    };
    let mut adjacency = nodes
        .keys()
        .map(|name| (name.clone(), BTreeSet::new()))
        .collect::<BTreeMap<_, _>>();
    for (name, node) in &nodes {
        for (_, consumers) in node.outputs.values() {
            for consumer in consumers {
                if nodes.contains_key(consumer) {
                    adjacency.get_mut(name).unwrap().insert(consumer.clone());
                }
            }
        }
        for dependency in node.inputs_or.iter().flatten() {
            if let Some((provider, _)) = super::compiler::dependency_source(dependency) {
                if let Some(targets) = adjacency.get_mut(&provider) {
                    targets.insert(name.clone());
                }
            }
        }
    }
    bfs_reachable(&adjacency, start)
}

pub fn reachability(graph: &StructuredGraph) -> BTreeMap<String, BTreeSet<String>> {
    let nodes = nodes(graph);
    let mut adjacency = nodes
        .keys()
        .map(|name| (name.clone(), BTreeSet::new()))
        .collect::<BTreeMap<_, _>>();
    for (name, node) in &nodes {
        for (_, consumers) in node.outputs.values() {
            for consumer in consumers {
                if nodes.contains_key(consumer) {
                    adjacency.get_mut(name).unwrap().insert(consumer.clone());
                }
            }
        }
        for dep in node.inputs_or.iter().flatten() {
            if let Some(provider) = source(&dep.source, &nodes) {
                adjacency.get_mut(&provider).unwrap().insert(name.clone());
            }
        }
    }
    let mut result = BTreeMap::new();
    for start in nodes.keys() {
        result.insert(start.clone(), bfs_reachable(&adjacency, start.clone()));
    }
    result
}
fn target_name(target: &Value) -> String {
    format!(
        "{}.{}.{}",
        target["role"].as_str().unwrap_or_default(),
        if target["is_graph_call"].as_bool().unwrap_or(false) {
            "graph_call"
        } else {
            "interface"
        },
        target["interface"].as_str().unwrap_or_default()
    )
}
fn target_key(target: &Value) -> String {
    format!(
        "{}.{}",
        target["role"].as_str().unwrap_or_default(),
        target["interface"].as_str().unwrap_or_default()
    )
}
pub fn target_reachable(
    graph: &StructuredGraph,
    next: &[Value],
    targets: &[Value],
) -> Vec<Vec<usize>> {
    let reachable = reachability(graph);
    let target_names = targets.iter().map(target_name).collect::<Vec<_>>();
    next.iter()
        .map(|item| {
            target_names
                .iter()
                .enumerate()
                .filter_map(|(index, name)| {
                    reachable
                        .get(&target_name(item))
                        .is_some_and(|names| names.contains(name))
                        .then_some(index)
                })
                .collect()
        })
        .collect()
}
fn strings(value: &Value) -> BTreeSet<String> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect()
}
fn diamond_key(value: &Value) -> (String, String) {
    (
        value["consumer"].as_str().unwrap_or_default().into(),
        value["or_group_index"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| value["or_group_index"].to_string()),
    )
}
pub fn analyze_downstream(
    graph: &StructuredGraph,
    role: &str,
    interface: &str,
    output_keys: &[String],
    parents: &[Value],
    root: &Value,
    active_call: Option<&str>,
) -> Value {
    let nodes = nodes(graph);
    let primary = format!("{role}.interface.{interface}");
    let fallback = format!("{role}.graph_call.{interface}");
    let Some((source_name, source_node)) = nodes
        .get_key_value(&primary)
        .or_else(|| nodes.get_key_value(&fallback))
    else {
        return json!({"plans":[],"diamonds":[]});
    };
    let available = output_keys.iter().cloned().collect::<BTreeSet<_>>();
    let source_diamonds = source_node
        .diamond_sources
        .iter()
        .map(|value| (diamond_key(value), value))
        .collect::<BTreeMap<_, _>>();
    let mut candidates = IndexMap::<(String, String), (Vec<String>, Vec<String>)>::new();
    let mut add = |consumer: &Node, or_group: String| {
        if active_call.is_some_and(|active| {
            consumer.interface_name.is_empty() && consumer.call_name != active
        }) {
            return;
        }
        let key = (consumer.full_name(), or_group.clone());
        if candidates.contains_key(&key) {
            return;
        }
        let dependencies = groups(consumer)
            .into_iter()
            .find(|(name, _)| name == &or_group)
            .map(|(_, group)| group.as_slice())
            .unwrap_or(&[]);
        let all = dependencies.iter().map(field).collect();
        let own = dependencies
            .iter()
            .filter(|dep| source(&dep.source, &nodes).as_ref() == Some(source_name))
            .map(field)
            .collect();
        candidates.insert(key, (own, all));
    };
    for (key, consumers) in source_node.outputs.values() {
        if !available.contains(key) {
            continue;
        }
        for name in consumers {
            if let Some(consumer) = nodes.get(name) {
                if let Some(group) = matching_group(consumer, source_name, key) {
                    add(consumer, group);
                }
            }
        }
    }
    if source_node.interface_name.is_empty() || source_node.outputs.is_empty() {
        for consumer in &graph.all_nodes {
            if consumer.full_name() == *source_name {
                continue;
            }
            for (name, group) in groups(consumer) {
                if group
                    .iter()
                    .any(|dep| source(&dep.source, &nodes).as_ref() == Some(source_name))
                {
                    add(consumer, name);
                }
            }
        }
    }
    let mut next = Vec::new();
    for ((consumer_name, group), (own, all)) in candidates {
        let consumer = nodes[&consumer_name];
        let key = (consumer_name.clone(), group.clone());
        let partial = source_diamonds.contains_key(&key)
            || graph.all_nodes.iter().any(|node| {
                node.full_name() != *source_name
                    && node.diamond_sources.iter().any(|diamond| {
                        diamond_key(diamond) == key
                            && strings(&diamond["nodes_on_path"]).contains(source_name)
                    })
            });
        let fields = if partial {
            if own.is_empty() {
                continue;
            }
            own
        } else {
            all
        };
        if !fields.iter().all(|key| available.contains(key)) {
            continue;
        }
        let parts = consumer_name.split('.').collect::<Vec<_>>();
        next.push(json!({"role":parts.first().copied().unwrap_or_default(),"interface":parts.get(2).copied().unwrap_or_default(),"is_graph_call":consumer.interface_name.is_empty(),
            "ip":null,"port":null,"dp_idx":null,"ipc_path":null,"input_keys":fields,"diamond_partial_match":partial,"or_group":group}));
    }
    let mut convergence = IndexMap::<(String, String), usize>::new();
    let mut diamonds = Vec::new();
    let inherited = parents
        .iter()
        .map(|parent| (target_key(parent), parent))
        .collect::<BTreeMap<_, _>>();
    for diamond in &source_node.diamond_sources {
        let key = diamond_key(diamond);
        if convergence.contains_key(&key) {
            continue;
        }
        let parts = key.0.split('.').collect::<Vec<_>>();
        let mut target = json!({"role":parts.first().copied().unwrap_or_default(),"interface":parts.get(2).copied().unwrap_or_default(),
            "is_graph_call":nodes.get(&key.0).is_some_and(|node|node.interface_name.is_empty()),"root_path":root,"parent_path":root,
            "ip":null,"port":null,"dp_idx":null,"ipc_path":null,"expend_path_list":[],"path_owner":null,
            "expected_ctrl_count":diamond.get("indirect_branch_count").and_then(Value::as_i64).unwrap_or(0)});
        if let Some(parent) = inherited.get(&target_key(&target)) {
            let count = target["expected_ctrl_count"]
                .as_i64()
                .unwrap_or(0)
                .max(parent["expected_ctrl_count"].as_i64().unwrap_or(0));
            target = (*parent).clone();
            target["root_path"] = root.clone();
            target["parent_path"] = root.clone();
            target["expend_path_list"] = json!([]);
            target["expected_ctrl_count"] = json!(count);
        }
        convergence.insert(key, diamonds.len());
        diamonds.push(target);
    }
    let inheritance = target_reachable(graph, &next, parents);
    let plans = next
        .iter()
        .zip(inheritance)
        .map(|(target, inherited)| {
            let full = target_name(target);
            let mut seen = BTreeSet::new();
            let mut indices = Vec::new();
            for diamond in &source_node.diamond_sources {
                let key = diamond_key(diamond);
                if full != *source_name
                    && full != key.0
                    && strings(&diamond["nodes_on_path"]).contains(&full)
                {
                    if let Some(index) = convergence.get(&key) {
                        if seen.insert(*index) {
                            indices.push(*index);
                        }
                    }
                }
            }
            json!({"target":target,"diamond_indices":indices,"inheritance_indices":inherited})
        })
        .collect::<Vec<_>>();
    json!({"plans":plans,"diamonds":diamonds})
}
