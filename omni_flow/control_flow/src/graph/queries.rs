//! Existing public parser metadata queries, independent from graph execution.
use super::compiler::dependency_source;
use super::model::{Node, StrategyInfo, StructuredGraph};
use crate::observability::config::value_truthy;
use crate::{Error, Result};
use serde_json::{json, Value};
use std::collections::BTreeSet;
fn sequential(node: &Node) -> bool {
    node.load_balance.as_ref().is_some_and(|info| {
        info.details
            .get("keep_sequential_order")
            .is_some_and(value_truthy)
    })
}
pub fn load_balance(info: Option<&StrategyInfo>) -> StrategyInfo {
    let Some(info) = info else {
        return StrategyInfo {
            name: "RoundRobinLoadBalance".into(),
            ..Default::default()
        };
    };
    match info.name.as_str() {
        "BroadcastLoadBalance" => StrategyInfo {
            name: info.name.clone(),
            ..Default::default()
        },
        "KeyedLoadBalance" | "SessionLoadBalance" => {
            let mut details = indexmap::IndexMap::new();
            if let Some(key) = info.details.get("input_key_name") {
                details.insert("input_key_name".into(), key.clone());
            }
            if let Some(key) = info.details.get("route_key") {
                details.insert("route_key".into(), key.clone());
            }
            if let Some(order) = info.details.get("keep_sequential_order") {
                details.insert("keep_sequential_order".into(), json!(value_truthy(order)));
            }
            if let Some(ttl) = info.details.get("session_ttl_seconds") {
                if !ttl.is_null() {
                    details.insert("session_ttl_seconds".into(), ttl.clone());
                }
            }
            StrategyInfo {
                name: info.name.clone(),
                details,
            }
        }
        _ => StrategyInfo {
            name: "RoundRobinLoadBalance".into(),
            ..Default::default()
        },
    }
}
pub fn parser_query(
    graph: &StructuredGraph,
    operation: &str,
    role: &str,
    interface: &str,
    args: &Value,
) -> Result<Value> {
    let interface_key = format!("{role}.interface.{interface}");
    let call_key = format!("{role}.graph_call.{interface}");
    let node = graph
        .interface_nodes
        .get(&interface_key)
        .or_else(|| graph.graph_call_nodes.get(&call_key));
    match operation {
        "analyze_downstream" => {
            let output = serde_json::from_value::<Vec<String>>(
                args.get("output_keys")
                    .cloned()
                    .unwrap_or_else(|| json!([])),
            )
            .map_err(|error| Error::Runtime(error.to_string()))?;
            let parents = args
                .get("parent_dependence_targets")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            Ok(super::topology::analyze_downstream(
                graph,
                role,
                interface,
                &output,
                parents,
                &args.get("root_path").cloned().unwrap_or_else(|| json!("")),
                args.get("active_graph_call_name").and_then(Value::as_str),
            ))
        }
        "analyze_target_reachable" => Ok(json!(super::topology::target_reachable(
            graph,
            args.get("next")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[]),
            args.get("target")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[])
        ))),
        "reachability" => Ok(json!(super::topology::reachability(graph))),
        "get_loadbalance_strategy" => Ok(json!(load_balance(
            node.and_then(|node| node.load_balance.as_ref())
        ))),
        "get_batching_strategy" => {
            let name = node
                .and_then(|node| node.batching_strategy.as_ref())
                .map(|info| {
                    info.name
                        .strip_prefix("BatchingStrategy.")
                        .unwrap_or(&info.name)
                });
            Ok(json!(match name {
                Some("DynamicBatching") => "DynamicBatching",
                Some("ContinueBatching") => "ContinueBatching",
                _ => "NoBatching",
            }))
        }
        "get_interface_name_maps" => Ok(graph
            .interface_nodes
            .get(&interface_key)
            .map(|node| json!([node.input_name_map, node.output_name_map]))
            .unwrap_or_else(|| json!([{}, {}]))),
        "get_interface_passthrough_keys" => Ok(graph
            .interface_nodes
            .get(&interface_key)
            .map(|node| json!(node.passthrough_keys))
            .unwrap_or_else(|| json!({}))),
        "get_graph_call_name_maps" => Ok(graph
            .graph_call_nodes
            .get(&call_key)
            .map(|node| {
                json!([
                    node.input_name_map,
                    node.wait_output_name_map,
                    node.finish_flag_name_map
                ])
            })
            .unwrap_or_else(|| json!([{}, {}, {}]))),
        "needs_seq_ordering" => {
            let needs = if let Some(node) = graph.interface_nodes.get(&interface_key) {
                sequential(node)
            } else {
                graph.graph_call_nodes.get(&call_key).is_some_and(|node| {
                    node.wait_outputs_or
                        .iter()
                        .chain(&node.finish_flags_or)
                        .flatten()
                        .filter_map(dependency_source)
                        .any(|(source, _)| {
                            graph
                                .interface_nodes
                                .get(&source)
                                .is_some_and(|node| sequential(node))
                        })
                })
            };
            Ok(json!(needs))
        }
        "check_sequence_depency" => {
            let source = graph
                .graph_call_nodes
                .get(&call_key)
                .or_else(|| graph.interface_nodes.get(&interface_key));
            let Some(source) = source else {
                return Ok(json!([]));
            };
            let source_name = source.full_name();
            let root = args.get("root_path").cloned().unwrap_or(Value::Null);
            let targets = graph.all_nodes.iter().filter(|node| !node.interface_name.is_empty() && sequential(node))
                .filter(|node| node.inputs_or.iter().flatten().filter_map(dependency_source).any(|(name,_)|name==source_name)
                    || source.outputs.values().any(|(_,consumers)|consumers.contains(&node.full_name())))
                .map(|node|json!({"role":node.role,"interface":node.interface_name,"is_graph_call":false,"root_path":root,"parent_path":root})).collect::<Vec<_>>();
            Ok(json!(targets))
        }
        "classify_graph_call_keys" => {
            let keys = args
                .get("keys")
                .and_then(Value::as_array)
                .ok_or_else(|| Error::Runtime("missing graph call keys".into()))?;
            let Some(node) = graph.graph_call_nodes.get(&call_key) else {
                return Ok(Value::Object(
                    keys.iter()
                        .filter_map(Value::as_str)
                        .map(|key| (key.into(), json!({"kind":"unknown","group_idx":null})))
                        .collect(),
                ));
            };
            let fields = |group: &Vec<super::model::Dependency>| {
                group
                    .iter()
                    .filter_map(|dep| {
                        dep.local_name
                            .as_ref()
                            .filter(|name| !name.is_empty())
                            .or_else(|| dep.source_output.as_ref().filter(|name| !name.is_empty()))
                    })
                    .map(|name| name.rsplit('.').next().unwrap().to_owned())
                    .collect::<BTreeSet<_>>()
            };
            let incoming = keys
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect::<BTreeSet<_>>();
            let finished = node
                .finish_flags_or
                .iter()
                .enumerate()
                .find_map(|(index, group)| {
                    let names = fields(group);
                    (!names.is_empty() && names.is_subset(&incoming)).then_some((index, names))
                });
            let matching = |groups: &Vec<Vec<super::model::Dependency>>, key: &str| {
                groups.iter().position(|group| {
                    group.iter().any(|dep| {
                        dep.local_name.as_deref() == Some(key)
                            || dep.source_output.as_deref() == Some(key)
                    })
                })
            };
            let mut result = serde_json::Map::new();
            for key in keys.iter().filter_map(Value::as_str) {
                let classified = if let Some((index, names)) = &finished {
                    if names.contains(key) {
                        json!({"kind":"finish_or","group_idx":index})
                    } else if let Some(index) = matching(&node.wait_outputs_or, key) {
                        json!({"kind":"wait_or","group_idx":index})
                    } else {
                        json!({"kind":"unknown","group_idx":null})
                    }
                } else if let Some(index) = matching(&node.wait_outputs_or, key) {
                    json!({"kind":"wait_or","group_idx":index})
                } else if let Some(index) = matching(&node.finish_flags_or, key) {
                    json!({"kind":"finish_or","group_idx":index})
                } else {
                    json!({"kind":"unknown","group_idx":null})
                };
                result.insert(key.into(), classified);
            }
            Ok(Value::Object(result))
        }
        _ => Err(Error::Runtime(format!(
            "unknown parser query {operation:?}"
        ))),
    }
}
