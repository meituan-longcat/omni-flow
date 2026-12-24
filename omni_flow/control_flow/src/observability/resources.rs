//! Read-only topology and per-DP telemetry snapshot (`core.resources.snapshot`).
//!
//! Dynamic conversion planning and mutation endpoints (`core.resources.convert`,
//! `core.resources.operations`) live in `crate::discovery::resource_planner`.

use crate::{
    discovery::{
        registry::RoleInventory,
        resource_planner::{collect_scope_summaries, send_json},
    },
    extensions::{ExecutionContract, HttpImplementation, Implementation, Registry},
    graph::{
        compiler::{CompiledGraph, DATA_FORWARD, GC_FINISH, GC_WAIT},
        model::{Node, StrategyInfo},
    },
    transport::http::Handler,
    Result,
};
pub use crate::discovery::resource_planner::{plan_from_group_counts, plan_from_target_counts};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::Arc,
};

fn extract_pool_utilization(resources: &Value) -> Option<f64> {
    let pools = resources.as_object()?;
    let mut max_util: Option<f64> = None;
    for pool in pools.values() {
        if let Some(kinds) = pool.get("kinds").and_then(Value::as_array) {
            if !kinds.is_empty()
                && !kinds
                    .iter()
                    .filter_map(Value::as_str)
                    .any(|kind| matches!(kind, "kv" | "history"))
            {
                continue;
            }
        }
        let load = pool.get("load").unwrap_or(pool);
        let Some(cap) = load.get("capacity").and_then(Value::as_f64) else {
            continue;
        };
        let Some(avail) = load
            .get("effective_available")
            .and_then(Value::as_f64)
            .or_else(|| load.get("available").and_then(Value::as_f64))
        else {
            continue;
        };
        if cap > 0.0 && avail.is_finite() {
            let util = ((cap - avail) / cap).clamp(0.0, 1.0);
            max_util = Some(max_util.map_or(util, |prev| prev.max(util)));
        }
    }
    max_util
}

fn resolve_interface_busy_threshold(role: &str, interface: &str, scheduling: Option<&Value>) -> f64 {
    let default_threshold = crate::hyperparams::observability::RESOURCE_BUSY_UTIL_THRESHOLD;
    let Some(sched) = scheduling.and_then(Value::as_object) else {
        return default_threshold;
    };
    if !interface.is_empty() {
        let short_key = format!("{role}.{interface}");
        let canonical_key = format!("{role}.interface.{interface}");
        if let Some(overrides) = sched.get("interface_overrides").and_then(Value::as_object) {
            for key in [canonical_key.as_str(), short_key.as_str(), interface] {
                if let Some(ratio) = overrides
                    .get(key)
                    .and_then(Value::as_object)
                    .and_then(|obj| obj.get("max_busy_ratio"))
                    .and_then(Value::as_f64)
                    .filter(|value| value.is_finite() && *value >= 0.0 && *value <= 10.0)
                {
                    return ratio;
                }
            }
        }
    }
    resolve_role_busy_threshold(role, scheduling)
}

fn resolve_role_busy_threshold(role: &str, scheduling: Option<&Value>) -> f64 {
    let default_threshold = crate::hyperparams::observability::RESOURCE_BUSY_UTIL_THRESHOLD;
    let Some(sched) = scheduling.and_then(Value::as_object) else {
        return default_threshold;
    };
    let iface_ratio = sched
        .get("interface_overrides")
        .and_then(Value::as_object)
        .and_then(|overrides| {
            let prefix_iface = format!("{role}.interface.");
            let prefix_short = format!("{role}.");
            overrides
                .iter()
                .filter(|(key, _)| key.starts_with(&prefix_iface) || key.starts_with(&prefix_short))
                .filter_map(|(_, entry)| {
                    entry
                        .as_object()
                        .and_then(|obj| obj.get("max_busy_ratio"))
                        .and_then(Value::as_f64)
                        .filter(|value| value.is_finite() && *value >= 0.0 && *value <= 10.0)
                })
                .reduce(f64::min)
        });
    if let Some(ratio) = iface_ratio {
        return ratio;
    }
    let override_ratio = sched
        .get("role_overrides")
        .and_then(Value::as_object)
        .and_then(|ov| ov.get(role))
        .and_then(Value::as_object)
        .and_then(|entry| entry.get("max_busy_ratio"))
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite() && *value >= 0.0 && *value <= 10.0);
    if let Some(ratio) = override_ratio {
        return ratio;
    }
    sched
        .get("cache_affinity")
        .and_then(Value::as_object)
        .and_then(|ca| ca.get("max_busy_ratio"))
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite() && *value >= 0.0 && *value <= 10.0)
        .unwrap_or(default_threshold)
}

fn format_load_balance_label(lb: &StrategyInfo) -> String {
    if let Some(key) = lb.details.get("input_key_name").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        return format!("{}({key})", lb.name);
    }
    if let Some(ttl) = lb.details.get("session_ttl_seconds").and_then(Value::as_u64) {
        return format!("{}(ttl={ttl}s)", lb.name);
    }
    if let Some(route_key) = lb
        .details
        .get("route_key")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty() && *s != "req.session_id")
    {
        return format!("{}({route_key})", lb.name);
    }
    lb.name.clone()
}

fn node_has_branch_routing(node: &Node) -> bool {
    node.config.contains_key("short_prefill_role")
        || node.config.contains_key("long_prefill_role")
        || node.config.contains_key("branch_routing")
        || node.config.contains_key("secondary_dispatch")
}

fn extract_secondary_dispatch_targets(node: &Node) -> Option<Value> {
    if !node_has_branch_routing(node) {
        return None;
    }
    let mut targets = serde_json::Map::new();
    if let Some(primary) = node
        .config
        .get("primary_role")
        .or_else(|| node.config.get("short_prefill_role"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        targets.insert("primary_role".into(), Value::String(primary.into()));
    }
    if let Some(secondary) = node
        .config
        .get("secondary_role")
        .or_else(|| node.config.get("long_prefill_role"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        targets.insert("secondary_role".into(), Value::String(secondary.into()));
    }
    if let Some(downstream) = node
        .config
        .get("downstream_role")
        .or_else(|| node.config.get("decode_role"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        targets.insert("downstream_role".into(), Value::String(downstream.into()));
    }
    if let Some(param) = node
        .config
        .get("global_parameter")
        .or_else(|| node.config.get("parameter"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        targets.insert("global_parameter".into(), Value::String(param.into()));
    }
    if let Some(policy_impl) = node
        .config
        .get("route_policy_implementation")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        targets.insert(
            "route_policy_implementation".into(),
            Value::String(policy_impl.into()),
        );
    }
    (!targets.is_empty()).then_some(Value::Object(targets))
}

fn compute_interface_stages(
    node_ids: &BTreeSet<String>,
    forward_edges: &BTreeSet<(String, String)>,
    roots: &BTreeSet<String>,
) -> HashMap<String, usize> {
    let mut adj: HashMap<String, BTreeSet<String>> = HashMap::new();
    let mut indegree: HashMap<String, usize> = node_ids.iter().map(|id| (id.clone(), 0)).collect();
    for (src, dst) in forward_edges {
        if src == dst || !node_ids.contains(src) || !node_ids.contains(dst) {
            continue;
        }
        if adj.entry(src.clone()).or_default().insert(dst.clone()) {
            *indegree.entry(dst.clone()).or_insert(0) += 1;
        }
    }
    let mut stage: HashMap<String, usize> = node_ids.iter().map(|id| (id.clone(), 0)).collect();
    let mut zero_in: Vec<String> = indegree
        .iter()
        .filter(|&(_, &deg)| deg == 0)
        .map(|(id, _)| id.clone())
        .collect();
    zero_in.sort();
    let mut queue: std::collections::VecDeque<String> = zero_in.into();
    let mut visited = BTreeSet::new();
    while let Some(node_id) = queue.pop_front() {
        if !visited.insert(node_id.clone()) {
            continue;
        }
        let cur_stage = stage[&node_id];
        if let Some(nexts) = adj.get(&node_id) {
            for next in nexts {
                let entry = stage.entry(next.clone()).or_insert(0);
                if *entry <= cur_stage {
                    *entry = cur_stage + 1;
                }
                if let Some(deg) = indegree.get_mut(next) {
                    *deg = deg.saturating_sub(1);
                    if *deg == 0 {
                        queue.push_back(next.clone());
                    }
                }
            }
        }
    }
    if visited.len() < node_ids.len() {
        let mut bfs: std::collections::VecDeque<String> = visited.iter().cloned().collect();
        if bfs.is_empty() {
            bfs.extend(roots.iter().filter(|r| node_ids.contains(*r)).cloned());
        }
        if bfs.is_empty() {
            if let Some(first) = node_ids.iter().next() {
                bfs.push_back(first.clone());
            }
        }
        while let Some(node_id) = bfs.pop_front() {
            let cur_stage = stage.get(&node_id).copied().unwrap_or(0);
            if let Some(nexts) = adj.get(&node_id) {
                for next in nexts {
                    if visited.insert(next.clone()) {
                        stage.insert(next.clone(), cur_stage + 1);
                        bfs.push_back(next.clone());
                    }
                }
            }
        }
    }
    stage
}

#[derive(Clone, Debug)]
struct InterfaceNodeMeta {
    id: String,
    role: String,
    interface: String,
    node_kind: &'static str,
    graphs: BTreeSet<String>,
    graph_stages: BTreeMap<String, usize>,
    is_ingress: bool,
    emits_graph_output: bool,
    has_remote_caller: bool,
    has_non_ingress_upstream: bool,
    load_balance: Option<StrategyInfo>,
    batching_strategy: Option<String>,
    has_branch_routing: bool,
    secondary_dispatch_targets: Option<Value>,
}

#[derive(Clone, Debug)]
struct RoleLoadStats {
    replicas: usize,
    fresh_replicas: usize,
    running_total: usize,
    queued_total: usize,
    waiting_downstream_total: usize,
    self_active_total: usize,
    max_running_total: Option<usize>,
    pool_utilization: Option<f64>,
}

/// Compute clean left-to-right pipeline stages (0 = ingress, increasing downstream)
/// from graph edges. Ignores self-loops and return edges back to ingress roots so
/// multi-turn/callback edges back into `entry` (e.g. `vision_encoder -> entry`,
/// `llm -> entry`) do not collapse the pipeline into a single cycle at Stage 0.
fn compute_pipeline_stages_with_roots(
    roles: &BTreeSet<String>,
    edges: &BTreeSet<(String, String, String)>,
    declared_roots: &BTreeSet<String>,
) -> HashMap<String, usize> {
    let roots: BTreeSet<String> = declared_roots
        .iter()
        .filter(|r| roles.contains(*r))
        .cloned()
        .collect();
    let mut adj: HashMap<String, BTreeSet<String>> = HashMap::new();
    for (_, src, dst) in edges {
        if src == dst {
            continue;
        }
        if !roots.is_empty() && roots.contains(dst) && !roots.contains(src) {
            continue;
        }
        adj.entry(src.clone()).or_default().insert(dst.clone());
    }
    let mut indegree: HashMap<String, usize> = roles.iter().map(|r| (r.clone(), 0)).collect();
    for nexts in adj.values() {
        for dst in nexts {
            *indegree.entry(dst.clone()).or_insert(0) += 1;
        }
    }
    let mut stage: HashMap<String, usize> = roles.iter().map(|r| (r.clone(), 0)).collect();
    let mut queue: std::collections::VecDeque<String> = indegree
        .iter()
        .filter(|&(_, &deg)| deg == 0)
        .map(|(role, _)| role.clone())
        .collect();
    let mut visited = BTreeSet::new();
    while let Some(node) = queue.pop_front() {
        if !visited.insert(node.clone()) {
            continue;
        }
        let cur_stage = stage[&node];
        if let Some(nexts) = adj.get(&node) {
            for next in nexts {
                let entry = stage.entry(next.clone()).or_insert(0);
                if *entry <= cur_stage {
                    *entry = cur_stage + 1;
                }
                if let Some(deg) = indegree.get_mut(next) {
                    *deg = deg.saturating_sub(1);
                    if *deg == 0 {
                        queue.push_back(next.clone());
                    }
                }
            }
        }
    }
    // Deterministically place any remaining strongly-connected roles by BFS from roots.
    if visited.len() < roles.len() {
        let mut bfs: std::collections::VecDeque<String> = visited.iter().cloned().collect();
        if bfs.is_empty() {
            bfs.extend(roots.iter().cloned());
        }
        while let Some(node) = bfs.pop_front() {
            let cur = stage.get(&node).copied().unwrap_or(0);
            if let Some(nexts) = adj.get(&node) {
                for next in nexts {
                    if visited.insert(next.clone()) {
                        stage.insert(next.clone(), cur + 1);
                        bfs.push_back(next.clone());
                    }
                }
            }
        }
    }
    stage
}

/// Evaluate per-role load state while discounting downstream backpressure.
///
/// Uses reverse topological order (downstream -> upstream) so a role whose
/// running requests are mostly blocked waiting on a busy downstream is
/// classified as `backpressured` rather than falsely `busy`.
fn evaluate_role_states(
    stats: &HashMap<String, RoleLoadStats>,
    edges: &BTreeSet<(String, String, String)>,
    stages: &HashMap<String, usize>,
    ingress_roles: &BTreeSet<String>,
    scheduling: Option<&Value>,
) -> HashMap<String, (&'static str, String)> {
    const BACKPRESSURE_RATIO_THRESHOLD: f64 =
        crate::hyperparams::observability::RESOURCE_BACKPRESSURE_RATIO_THRESHOLD;

    let mut downstream_map: HashMap<String, BTreeSet<String>> = HashMap::new();
    let mut returns_to_ingress: BTreeSet<String> = BTreeSet::new();
    for (_, src, dst) in edges {
        if src != dst {
            if !ingress_roles.is_empty() && ingress_roles.contains(dst) && !ingress_roles.contains(src) {
                returns_to_ingress.insert(src.clone());
                continue;
            }
            downstream_map
                .entry(src.clone())
                .or_default()
                .insert(dst.clone());
        }
    }
    // Topology-driven relay for pre-stages (e.g. encoders returning into an ingress router):
    // propagate downstream busyness from roles fed by that ingress router so pre-stages do not
    // miss backpressure because of the return-to-ingress edge.
    for pre_role in &returns_to_ingress {
        let has_direct_forward = downstream_map.get(pre_role).is_some_and(|targets| !targets.is_empty());
        if has_direct_forward {
            continue;
        }
        let mut relayed = BTreeSet::new();
        for root in ingress_roles {
            if let Some(root_targets) = downstream_map.get(root) {
                if root_targets.contains(pre_role) {
                    for target in root_targets {
                        if target != pre_role && !returns_to_ingress.contains(target) {
                            relayed.insert(target.clone());
                        }
                    }
                }
            }
        }
        if !relayed.is_empty() {
            downstream_map
                .entry(pre_role.clone())
                .or_default()
                .extend(relayed);
        }
    }

    let non_ingress_running_total: usize = stats
        .iter()
        .filter(|(role, _)| !ingress_roles.contains(*role))
        .map(|(_, role_stats)| role_stats.running_total)
        .sum();

    let mut ordered: Vec<String> = stats.keys().cloned().collect();
    ordered.sort_by(|a, b| {
        stages
            .get(b)
            .copied()
            .unwrap_or(0)
            .cmp(&stages.get(a).copied().unwrap_or(0))
            .then_with(|| a.cmp(b))
    });

    let mut states: HashMap<String, (&'static str, String)> = HashMap::new();
    for role in ordered {
        let s = &stats[&role];
        if s.replicas == 0 || s.fresh_replicas == 0 {
            states.insert(role, ("unknown", "指标缺失或过期".into()));
            continue;
        }
        let busy_threshold = resolve_role_busy_threshold(&role, scheduling);
        let is_ingress = ingress_roles.contains(&role);
        let downstream_busy = downstream_map.get(&role).is_some_and(|targets| {
            targets.iter().any(|dst| {
                matches!(
                    states.get(dst).map(|(st, _)| *st),
                    Some("busy" | "backpressured")
                )
            })
        });
        let effective_waiting = if is_ingress && downstream_busy {
            s.waiting_downstream_total
                .saturating_add(non_ingress_running_total)
                .min(s.running_total)
        } else {
            s.waiting_downstream_total.min(s.running_total)
        };
        let effective_self_active = s.running_total.saturating_sub(effective_waiting);
        let raw_util = s.max_running_total.and_then(|max_r| {
            (max_r > 0).then_some((s.running_total as f64) / (max_r as f64))
        });
        let wait_ratio = if s.running_total > 0 {
            (effective_waiting as f64) / (s.running_total as f64)
        } else {
            0.0
        };
        let pool_busy = s
            .pool_utilization
            .is_some_and(|util| util >= busy_threshold.min(0.95));
        let self_load_util = s.max_running_total.and_then(|max_r| {
            if max_r == 0 {
                return None;
            }
            let self_q = if wait_ratio < BACKPRESSURE_RATIO_THRESHOLD {
                s.queued_total
            } else {
                0
            };
            Some(((effective_self_active.saturating_add(self_q)) as f64) / (max_r as f64))
        });
        let self_busy = self_load_util.is_some_and(|util| util >= busy_threshold)
            || (busy_threshold <= 1.0 && s.queued_total > 0 && wait_ratio < BACKPRESSURE_RATIO_THRESHOLD);

        if self_busy || (pool_busy && !(downstream_busy && wait_ratio >= BACKPRESSURE_RATIO_THRESHOLD))
        {
            states.insert(
                role,
                (
                    "busy",
                    format!(
                        "自身活跃 {} / 排队 {}（扣除下游等待 {}）",
                        effective_self_active, s.queued_total, effective_waiting
                    ),
                ),
            );
        } else if (downstream_busy && (wait_ratio >= BACKPRESSURE_RATIO_THRESHOLD || s.queued_total > 0 || raw_util.is_some_and(|u| u >= busy_threshold.min(1.0))))
            || (s.waiting_downstream_total > 0 && wait_ratio >= BACKPRESSURE_RATIO_THRESHOLD)
        {
            states.insert(
                role,
                (
                    "backpressured",
                    format!(
                        "受下游反压：在途 {} 中 {} 等待下游，自身活跃 {}",
                        s.running_total, effective_waiting, effective_self_active
                    ),
                ),
            );
        } else if s.self_active_total == 0 && s.queued_total == 0 && s.running_total == 0 {
            states.insert(role, ("idle", "空闲".into()));
        } else {
            states.insert(
                role,
                (
                    "normal",
                    format!(
                        "正常：自身活跃 {} / 在途 {}",
                        effective_self_active, s.running_total
                    ),
                ),
            );
        }
    }
    states
}

pub fn snapshot(
    graphs: &HashMap<String, Arc<CompiledGraph>>,
    inventory: &RoleInventory,
    now: f64,
    conversion_enabled: bool,
    scopes: Vec<Value>,
) -> Value {
    snapshot_with_scheduling(graphs, inventory, now, conversion_enabled, scopes, None)
}

pub fn snapshot_with_scheduling(
    graphs: &HashMap<String, Arc<CompiledGraph>>,
    inventory: &RoleInventory,
    now: f64,
    conversion_enabled: bool,
    scopes: Vec<Value>,
    scheduling: Option<Value>,
) -> Value {
    let mut roles = BTreeSet::new();
    let mut links = BTreeSet::new();
    let mut ingress_roles = BTreeSet::new();
    let mut role_lb_specs: HashMap<String, BTreeSet<String>> = HashMap::new();
    let mut role_branch_nodes: HashMap<String, bool> = HashMap::new();
    let mut role_secondary_dispatch_targets: HashMap<String, Value> = HashMap::new();
    let mut interface_nodes_meta: BTreeMap<String, InterfaceNodeMeta> = BTreeMap::new();
    let mut interface_edge_fields: BTreeMap<(String, String, String, String), BTreeSet<String>> =
        BTreeMap::new();
    let mut all_interface_ids = BTreeSet::new();
    let mut all_interface_forward = BTreeSet::new();
    let mut all_interface_roots = BTreeSet::new();
    let mut graph_ids = graphs.keys().cloned().collect::<Vec<_>>();
    graph_ids.sort();
    for graph_id in &graph_ids {
        let Some(graph) = graphs.get(graph_id) else {
            continue;
        };
        let mut graph_node_ids = BTreeSet::new();
        let mut graph_roots = BTreeSet::new();
        let mut graph_forward = BTreeSet::new();
        let mut graph_call_ids = BTreeSet::new();
        for (node_key, node) in &graph.graph_call_nodes {
            if !node.role.is_empty() {
                ingress_roles.insert(node.role.clone());
            }
            graph_call_ids.insert(node_key.clone());
        }
        for (node_key, node) in &graph.interface_nodes {
            graph_node_ids.insert(node_key.clone());
            all_interface_ids.insert(node_key.clone());
            let iface_name = if !node.interface_name.is_empty() {
                node.interface_name.clone()
            } else {
                node_key.rsplit('.').next().unwrap_or(node_key).to_owned()
            };
            let has_branch = node_has_branch_routing(node);
            let sec_targets = extract_secondary_dispatch_targets(node);
            let entry = interface_nodes_meta
                .entry(node_key.clone())
                .or_insert_with(|| InterfaceNodeMeta {
                    id: node_key.clone(),
                    role: node.role.clone(),
                    interface: iface_name,
                    node_kind: "interface",
                    graphs: BTreeSet::new(),
                    graph_stages: BTreeMap::new(),
                    is_ingress: false,
                    emits_graph_output: false,
                    has_remote_caller: false,
                    has_non_ingress_upstream: false,
                    load_balance: node.load_balance.clone(),
                    batching_strategy: node.batching_strategy.as_ref().map(|b| b.name.clone()),
                    has_branch_routing: has_branch,
                    secondary_dispatch_targets: sec_targets.clone(),
                });
            entry.graphs.insert(graph_id.clone());
            if entry.load_balance.is_none() && node.load_balance.is_some() {
                entry.load_balance = node.load_balance.clone();
            }
            if entry.batching_strategy.is_none() {
                entry.batching_strategy = node.batching_strategy.as_ref().map(|b| b.name.clone());
            }
            if has_branch {
                entry.has_branch_routing = true;
            }
            if entry.secondary_dispatch_targets.is_none() && sec_targets.is_some() {
                entry.secondary_dispatch_targets = sec_targets;
            }
        }
        let nodes = graph
            .interface_nodes
            .iter()
            .chain(graph.graph_call_nodes.iter())
            .collect::<HashMap<_, _>>();
        for node in nodes.values() {
            roles.insert(node.role.clone());
            if node_has_branch_routing(node) {
                role_branch_nodes.insert(node.role.clone(), true);
                if let Some(targets) = extract_secondary_dispatch_targets(node) {
                    role_secondary_dispatch_targets
                        .insert(node.role.clone(), targets);
                }
            }
            if let Some(lb) = &node.load_balance {
                let desc = format_load_balance_label(lb);
                role_lb_specs.entry(node.role.clone()).or_default().insert(desc);
            }
        }
        for edge in graph.edges.values() {
            if let (Some(source), Some(target)) = (
                nodes.get(&edge.source_node),
                nodes.get(&edge.target_port.node_key),
            ) {
                links.insert((graph_id.clone(), source.role.clone(), target.role.clone()));
                let source_is_call = graph_call_ids.contains(&edge.source_node);
                let target_is_call = graph_call_ids.contains(&edge.target_port.node_key);
                if edge.signal_kind == DATA_FORWARD {
                    if source_is_call && !target_is_call {
                        graph_roots.insert(edge.target_port.node_key.clone());
                        all_interface_roots.insert(edge.target_port.node_key.clone());
                        if let Some(meta) = interface_nodes_meta.get_mut(&edge.target_port.node_key) {
                            meta.is_ingress = true;
                            if source.role != target.role {
                                meta.has_remote_caller = true;
                            }
                        }
                    } else if !source_is_call && !target_is_call {
                        let fields = interface_edge_fields
                            .entry((
                                graph_id.clone(),
                                edge.source_node.clone(),
                                edge.target_port.node_key.clone(),
                                edge.signal_kind.clone(),
                            ))
                            .or_default();
                        if !edge.field_mapping.source_field.is_empty() {
                            fields.insert(edge.field_mapping.source_field.clone());
                        }
                        graph_forward.insert((edge.source_node.clone(), edge.target_port.node_key.clone()));
                        all_interface_forward
                            .insert((edge.source_node.clone(), edge.target_port.node_key.clone()));
                        if let Some(meta) = interface_nodes_meta.get_mut(&edge.target_port.node_key) {
                            if source.role != target.role {
                                meta.has_remote_caller = true;
                                if !ingress_roles.contains(&source.role) {
                                    meta.has_non_ingress_upstream = true;
                                }
                            }
                        }
                    }
                } else if (edge.signal_kind == GC_WAIT || edge.signal_kind == GC_FINISH)
                    && !source_is_call
                {
                    if let Some(meta) = interface_nodes_meta.get_mut(&edge.source_node) {
                        meta.emits_graph_output = true;
                    }
                }
            }
        }
        let per_graph_stages =
            compute_interface_stages(&graph_node_ids, &graph_forward, &graph_roots);
        for (node_key, st) in per_graph_stages {
            if let Some(meta) = interface_nodes_meta.get_mut(&node_key) {
                meta.graph_stages.insert(graph_id.clone(), st);
            }
        }
    }
    let overall_interface_stages = compute_interface_stages(
        &all_interface_ids,
        &all_interface_forward,
        &all_interface_roots,
    );
    for role in inventory.keys() {
        roles.insert(role.clone());
    }
    let stages = compute_pipeline_stages_with_roots(&roles, &links, &ingress_roles);
    let mut role_stats: HashMap<String, RoleLoadStats> = HashMap::new();
    let mut per_role_instances: HashMap<String, Vec<Value>> = HashMap::new();
    let mut role_policies: HashMap<String, Option<String>> = HashMap::new();
    for role in &roles {
        let mut instances = inventory
            .get(role)
            .map(|rows| rows.values().collect::<Vec<_>>())
            .unwrap_or_default();
        instances.sort_by(|a, b| {
            (&a.ip, a.port, &a.instance_id).cmp(&(&b.ip, b.port, &b.instance_id))
        });
        let policy_name = instances
            .iter()
            .find_map(|inst| inst.load_policy.clone());
        role_policies.insert(role.clone(), policy_name);
        let mut fresh_replicas = 0usize;
        let mut running_total = 0usize;
        let mut queued_total = 0usize;
        let mut waiting_downstream_total = 0usize;
        let mut self_active_total = 0usize;
        let mut max_running_sum = 0usize;
        let mut has_max_running = false;
        let mut max_pool_util: Option<f64> = None;

        let rendered = instances
            .into_iter()
            .map(|instance| {
                let report = instance.load.as_ref();
                let fresh = report.is_some_and(|r| {
                    r.validate(instance.dp_size).is_ok()
                        && r.sampled_at.is_finite()
                        && (now - r.sampled_at).abs()
                            <= crate::hyperparams::observability::RESOURCE_REPORT_FRESHNESS_S
                });
                let (inst_running, inst_queued, inst_waiting, inst_self, inst_max) =
                    if let Some(r) = report.filter(|_| fresh) {
                        fresh_replicas += 1;
                        let waiting = r.waiting_downstream.min(r.running_requests);
                        let self_active = r.running_requests.saturating_sub(waiting);
                        running_total += r.running_requests;
                        queued_total += r.queued_requests;
                        waiting_downstream_total += waiting;
                        self_active_total += self_active;
                        if r.max_running_requests > 0 {
                            has_max_running = true;
                            max_running_sum += r.max_running_requests as usize;
                        }
                        (
                            Some(r.running_requests),
                            Some(r.queued_requests),
                            Some(waiting),
                            Some(self_active),
                            (r.max_running_requests > 0).then_some(r.max_running_requests),
                        )
                    } else {
                        (None, None, None, None, None)
                    };
                let dp = (0..instance.dp_size)
                    .map(|index| {
                        let load = report.and_then(|r| r.dp.get(&index.to_string()));
                        if fresh {
                            if let Some(util) = load.and_then(|l| extract_pool_utilization(&l.resources)) {
                                max_pool_util = Some(max_pool_util.map_or(util, |prev| prev.max(util)));
                            }
                        }
                        json!({
                            "dp_index": index,
                            "fresh": fresh,
                            "running_requests": if fresh {
                                load.map(|load| json!(load.running_requests)).unwrap_or(Value::Null)
                            } else {
                                Value::Null
                            },
                            "resources": if fresh {
                                load.map(|load| load.resources.clone()).unwrap_or(Value::Null)
                            } else {
                                Value::Null
                            }
                        })
                    })
                    .collect::<Vec<_>>();
                json!({
                    "instance_id": instance.instance_id,
                    "boot_id": instance.boot_id,
                    "ip": instance.ip,
                    "port": instance.port,
                    "status": instance.status,
                    "fresh": fresh,
                    "sampled_at": report.map(|r| r.sampled_at),
                    "sequence": report.map(|r| r.sequence),
                    "running_requests": inst_running,
                    "max_running_requests": inst_max,
                    "queued_requests": inst_queued,
                    "waiting_downstream": inst_waiting,
                    "self_active": inst_self,
                    "metrics": if fresh {
                        report.map(|r| json!(r.metrics)).unwrap_or_else(|| json!({}))
                    } else {
                        json!({})
                    },
                    "interface_metrics": if fresh {
                        report.map(|r| json!(r.interface_metrics)).unwrap_or_else(|| json!({}))
                    } else {
                        json!({})
                    },
                    "dp": dp
                })
            })
            .collect::<Vec<_>>();
        role_stats.insert(
            role.clone(),
            RoleLoadStats {
                replicas: rendered.len(),
                fresh_replicas,
                running_total,
                queued_total,
                waiting_downstream_total,
                self_active_total,
                max_running_total: has_max_running.then_some(max_running_sum),
                pool_utilization: max_pool_util,
            },
        );
        per_role_instances.insert(role.clone(), rendered);
    }
    let role_states = evaluate_role_states(
        &role_stats,
        &links,
        &stages,
        &ingress_roles,
        scheduling.as_ref(),
    );
    let sec_uncached = scheduling
        .as_ref()
        .and_then(|s| s.get("secondary_dispatch"))
        .and_then(|sd| sd.get("max_primary_uncached_tokens"))
        .and_then(Value::as_u64)
        .or_else(|| {
            scheduling
                .as_ref()
                .and_then(|s| s.get("cache_affinity"))
                .and_then(|ca| ca.get("short_max_uncached_tokens"))
                .and_then(Value::as_u64)
        })
        .unwrap_or(8192) as usize;
    let sec_hit_ratio = scheduling
        .as_ref()
        .and_then(|s| s.get("secondary_dispatch"))
        .and_then(|sd| sd.get("min_primary_hit_ratio"))
        .and_then(Value::as_f64)
        .or_else(|| {
            scheduling
                .as_ref()
                .and_then(|s| s.get("cache_affinity"))
                .and_then(|ca| ca.get("warm_hit_ratio_threshold"))
                .and_then(Value::as_f64)
        })
        .unwrap_or(0.70);
    let sec_busy_ratio = scheduling
        .as_ref()
        .and_then(|s| s.get("secondary_dispatch"))
        .and_then(|sd| sd.get("max_primary_busy_ratio"))
        .and_then(Value::as_f64)
        .unwrap_or(crate::hyperparams::observability::RESOURCE_BUSY_UTIL_THRESHOLD);

    let mut interface_rows = interface_nodes_meta
        .into_values()
        .map(|meta| {
            let role_stat = role_stats.get(&meta.role);
            let (state, reason) = role_states
                .get(&meta.role)
                .cloned()
                .unwrap_or(("unknown", "未知".into()));
            let stage = overall_interface_stages.get(&meta.id).copied().unwrap_or(0);
            let lb_label = meta.load_balance.as_ref().map(format_load_balance_label);
            let lb_json = meta
                .load_balance
                .as_ref()
                .and_then(|lb| serde_json::to_value(lb).ok())
                .unwrap_or(Value::Null);
            let summary_json = if let Some(s) = role_stat {
                json!({
                    "replicas": s.replicas,
                    "fresh_replicas": s.fresh_replicas,
                    "running_total": s.running_total,
                    "queued_total": s.queued_total,
                    "waiting_downstream_total": s.waiting_downstream_total,
                    "self_active_total": s.self_active_total,
                    "max_running_total": s.max_running_total,
                    "pool_utilization": s.pool_utilization,
                })
            } else {
                json!({
                    "replicas": 0,
                    "fresh_replicas": 0,
                    "running_total": 0,
                    "queued_total": 0,
                    "waiting_downstream_total": 0,
                    "self_active_total": 0,
                    "max_running_total": Value::Null,
                    "pool_utilization": Value::Null,
                })
            };
            let is_local_only = !meta.has_remote_caller
                && !meta
                    .load_balance
                    .as_ref()
                    .is_some_and(|lb| lb.name == "KeyedLoadBalance" || lb.name == "SessionLoadBalance");
            let eff_busy = resolve_interface_busy_threshold(
                &meta.role,
                &meta.interface,
                scheduling.as_ref(),
            );
            let tunable_params = crate::discovery::policy::load_balance_tunable_params(
                is_local_only,
                meta.has_branch_routing,
                eff_busy,
                sec_uncached,
                sec_hit_ratio,
                sec_busy_ratio,
            );
            let mut digests_by_metric: BTreeMap<String, Vec<&crate::discovery::metrics::MetricDigest>> =
                BTreeMap::new();
            if let Some(role_instances) = inventory.get(&meta.role) {
                let short_key = format!("{}.{}", meta.role, meta.interface);
                for inst in role_instances.values() {
                    let Some(report) = inst.load.as_ref() else {
                        continue;
                    };
                    let fresh = report.validate(inst.dp_size).is_ok()
                        && report.sampled_at.is_finite()
                        && (now - report.sampled_at).abs()
                            <= crate::hyperparams::observability::RESOURCE_REPORT_FRESHNESS_S;
                    if !fresh {
                        continue;
                    }
                    for iface_key in [meta.interface.as_str(), short_key.as_str(), meta.id.as_str()] {
                        if let Some(metric_map) = report.interface_digests.get(iface_key) {
                            for (metric_name, digest) in metric_map {
                                digests_by_metric
                                    .entry(metric_name.clone())
                                    .or_default()
                                    .push(digest);
                            }
                        }
                    }
                }
            }
            let mut metric_summaries: BTreeMap<String, crate::discovery::metrics::MetricSummary> =
                BTreeMap::new();
            for (metric_name, digests) in digests_by_metric {
                if let Some(summary) = crate::discovery::metrics::MetricDigest::merge_all(digests) {
                    metric_summaries.insert(metric_name, summary);
                }
            }
            json!({
                "id": meta.id,
                "role": meta.role,
                "interface": meta.interface,
                "node_kind": meta.node_kind,
                "graphs": meta.graphs.into_iter().collect::<Vec<_>>(),
                "stage": stage,
                "graph_stages": meta.graph_stages,
                "is_ingress": meta.is_ingress,
                "emits_graph_output": meta.emits_graph_output,
                "is_local_only": is_local_only,
                "has_non_ingress_upstream": meta.has_non_ingress_upstream,
                "load_balance": lb_json,
                "load_balance_label": lb_label,
                "batching_strategy": meta.batching_strategy,
                "load_policy": role_policies.get(&meta.role).cloned().flatten(),
                "has_branch_routing": meta.has_branch_routing,
                "secondary_dispatch_targets": meta.secondary_dispatch_targets.unwrap_or(Value::Null),
                "load_state": state,
                "load_reason": reason,
                "tunable_params": tunable_params,
                "metric_summaries": metric_summaries,
                "summary": summary_json,
            })
        })
        .collect::<Vec<_>>();
    interface_rows.sort_by(|a, b| {
        let key = |row: &Value| {
            (
                row.get("stage").and_then(Value::as_u64).unwrap_or(0),
                row.get("role").and_then(Value::as_str).unwrap_or("").to_owned(),
                row.get("interface").and_then(Value::as_str).unwrap_or("").to_owned(),
                row.get("id").and_then(Value::as_str).unwrap_or("").to_owned(),
            )
        };
        key(a).cmp(&key(b))
    });
    let interface_edges = interface_edge_fields
        .into_iter()
        .map(|((graph, source, target, signal_kind), fields)| {
            json!({
                "graph": graph,
                "source": source,
                "target": target,
                "signal_kind": signal_kind,
                "fields": fields.into_iter().collect::<Vec<_>>(),
            })
        })
        .collect::<Vec<_>>();
    let nodes = roles
        .into_iter()
        .map(|role| {
            let s = &role_stats[&role];
            let (state, reason) = role_states
                .get(&role)
                .cloned()
                .unwrap_or(("unknown", "未知".into()));
            let instances = per_role_instances.remove(&role).unwrap_or_default();
            let graph_lb: Vec<String> = role_lb_specs
                .get(&role)
                .map(|set| set.iter().cloned().collect())
                .unwrap_or_default();
            json!({
                "role": role,
                "stage": stages.get(&role).copied().unwrap_or(0),
                "load_state": state,
                "load_reason": reason,
                "load_policy": role_policies.get(&role).cloned().flatten(),
                "graph_load_balance": graph_lb,
                "is_ingress": ingress_roles.contains(&role),
                "has_branch_routing": role_branch_nodes.get(&role).copied().unwrap_or(false),
                "secondary_dispatch_targets": role_secondary_dispatch_targets
                    .get(&role)
                    .cloned()
                    .unwrap_or(Value::Null),
                "summary": {
                    "replicas": s.replicas,
                    "fresh_replicas": s.fresh_replicas,
                    "running_total": s.running_total,
                    "queued_total": s.queued_total,
                    "waiting_downstream_total": s.waiting_downstream_total,
                    "self_active_total": s.self_active_total,
                    "max_running_total": s.max_running_total,
                    "pool_utilization": s.pool_utilization,
                },
                "instances": instances
            })
        })
        .collect::<Vec<_>>();
    let mut body = json!({
        "success": true,
        "schema": "resources/v1",
        "sampled_at": now,
        "graphs": graph_ids,
        "roles": nodes,
        "edges": links
            .into_iter()
            .map(|(graph, source, target)| json!({"graph": graph, "source": source, "target": target}))
            .collect::<Vec<_>>(),
        "interfaces": interface_rows,
        "interface_edges": interface_edges,
        "capabilities": {
            "conversion": conversion_enabled,
            "full_resource_release": true
        },
        "resource_groups": scopes,
        "defaults": {
            "quiet_period_seconds": 300,
            "similar_fraction": 0.05
        }
    });
    if let Some(sched) = scheduling {
        if let Some(obj) = body.as_object_mut() {
            obj.insert("scheduling".into(), sched);
        }
    }
    body
}

pub fn register(registry: &Registry) -> Result<()> {
    registry.register_with_context(
        "core.resources.snapshot",
        Arc::new(|_, context| {
            let discovery = context.discovery;
            let graphs = Arc::new(context.compiled_graphs);
            let handler: Handler = Arc::new(move |_, exchange| {
                let discovery = discovery.clone();
                let graphs = graphs.clone();
                Box::pin(async move {
                    let Some(discovery) = discovery else {
                        return send_json(
                            &exchange,
                            503,
                            &json!({"success": false, "error": "resource monitor requires native discovery"}),
                        )
                        .await;
                    };
                    let (inventory, scopes_result) = tokio::join!(
                        discovery.get_all_ttl_alive_roles_async(),
                        discovery.list_resource_scopes_async(),
                    );
                    let (scopes, scope_list_error) = match scopes_result {
                        Ok(scopes) => (scopes, None),
                        Err(error) => (Vec::new(), Some(error.to_string())),
                    };
                    let now = super::wall_now();
                    let cluster_pool_fut = async {
                        let ns = discovery.resolve_cluster_namespace_async().await;
                        let sched = discovery.cluster_scheduler(ns).ok()?;
                        let snap = sched.cluster_pool_snapshot(now as u64).await.ok()?;
                        if snap.nodes_alive == 0
                            && snap.allocations_total == 0
                            && snap.allocation_policy.is_none()
                        {
                            return None;
                        }
                        serde_json::to_value(snap).ok()
                    };
                    let ((summaries, scope_errors), cluster_pool) = tokio::join!(
                        collect_scope_summaries(&discovery, scopes),
                        cluster_pool_fut,
                    );
                    let conversion_enabled = !summaries.is_empty();
                    let (status, response) = match inventory {
                        Ok(inventory) => {
                            let scheduling_json = serde_json::to_value(discovery.scheduling_config()).ok();
                            let mut body = snapshot_with_scheduling(
                                &graphs,
                                &inventory,
                                now,
                                conversion_enabled,
                                summaries,
                                scheduling_json,
                            );
                            if let Some(ver) = discovery.service_version() {
                                if let Some(obj) = body.as_object_mut() {
                                    obj.insert("service_version".into(), json!(ver));
                                }
                            }
                            if let Some(pool) = cluster_pool {
                                if let Some(obj) = body.as_object_mut() {
                                    obj.insert("cluster_pool".into(), pool);
                                }
                            }
                            if scope_list_error.is_some() || !scope_errors.is_empty() {
                                if let Some(obj) = body.as_object_mut() {
                                    obj.insert(
                                        "scope_errors".into(),
                                        json!({
                                            "list_error": scope_list_error,
                                            "scopes": scope_errors,
                                        }),
                                    );
                                }
                            }
                            (200, body)
                        }
                        Err(error) => (503, json!({"success": false, "error": error.to_string()})),
                    };
                    send_json(&exchange, status, &response).await
                })
            });
            Ok(Implementation::Http(HttpImplementation::new(
                handler,
                ExecutionContract::NATIVE,
            )))
        }),
    )?;
    crate::discovery::resource_planner::register(registry)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::{
        resource_operations::{DeploymentInventory, ManagedInstance, PlacementTemplate, ResourceScope},
        resource_plan::{InstanceVersion, ResourceVector},
    };
    use std::collections::BTreeMap;

    #[test]
    fn plan_from_target_counts_converts_released_gpu_to_target_role() {
        let scope = ResourceScope {
            deployment_id: "dep".into(),
            resource_group: "grp".into(),
        };
        let gpu0 = r#"["node-0","accelerator","GPU",0]"#.to_owned();
        let gpu1 = r#"["node-0","accelerator","GPU",1]"#.to_owned();
        let vec0 = ResourceVector {
            quantities: [(gpu0.clone(), 1)].into(),
        };
        let vec1 = ResourceVector {
            quantities: [(gpu1.clone(), 1)].into(),
        };
        let template = PlacementTemplate::SingleNode {
            cpu_microcores: 0,
            accelerator_kind: Some("GPU".into()),
            accelerator_count: 1,
        };
        let mut instances = BTreeMap::new();
        instances.insert(
            "p-0".into(),
            ManagedInstance {
                scope: scope.clone(),
                identity: InstanceVersion {
                    instance_id: "p-0".into(),
                    boot_id: "b0".into(),
                },
                role: "prefill".into(),
                resources: vec0.clone(),
                execution: None,
                exclusive_resources: [gpu0].into(),
            },
        );
        instances.insert(
            "d-0".into(),
            ManagedInstance {
                scope: scope.clone(),
                identity: InstanceVersion {
                    instance_id: "d-0".into(),
                    boot_id: "b1".into(),
                },
                role: "decode".into(),
                resources: vec1.clone(),
                execution: None,
                exclusive_resources: [gpu1].into(),
            },
        );
        let inventory = DeploymentInventory {
            scope,
            version: 3,
            instances,
            templates: [
                ("prefill".into(), template.clone()),
                ("decode".into(), template),
            ]
            .into(),
        };
        let targets = [("prefill".into(), 0), ("decode".into(), 2)].into();
        let plan = plan_from_target_counts(&inventory, &targets, 15).unwrap();
        assert_eq!(plan.inventory_version, 3);
        assert_eq!(plan.drain_policy.quiet_period_seconds, 15);
        assert_eq!(plan.remove.len(), 1);
        assert_eq!(plan.remove[0].instance.instance_id, "p-0");
        assert_eq!(plan.add.len(), 1);
        assert_eq!(plan.add[0].role, "decode");
        assert_eq!(plan.add[0].resources, vec0);
    }

    #[test]
    fn upstream_blocked_by_busy_downstream_is_classified_as_backpressured() {
        let roles: BTreeSet<String> = ["entry", "prefill", "decode"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let edges: BTreeSet<(String, String, String)> = [
            ("g".into(), "entry".into(), "prefill".into()),
            ("g".into(), "prefill".into(), "decode".into()),
        ]
        .into_iter()
        .collect();
        let roots: BTreeSet<String> = ["entry".to_owned()].into_iter().collect();
        let stages = compute_pipeline_stages_with_roots(&roles, &edges, &roots);
        assert_eq!(stages["entry"], 0);
        assert_eq!(stages["prefill"], 1);
        assert_eq!(stages["decode"], 2);

        let mut stats = HashMap::new();
        stats.insert(
            "decode".into(),
            RoleLoadStats {
                replicas: 1,
                fresh_replicas: 1,
                running_total: 10,
                queued_total: 4,
                waiting_downstream_total: 0,
                self_active_total: 10,
                max_running_total: Some(10),
                pool_utilization: Some(0.92),
            },
        );
        stats.insert(
            "prefill".into(),
            RoleLoadStats {
                replicas: 1,
                fresh_replicas: 1,
                running_total: 9,
                queued_total: 2,
                waiting_downstream_total: 8,
                self_active_total: 1,
                max_running_total: Some(10),
                pool_utilization: Some(0.30),
            },
        );
        stats.insert(
            "entry".into(),
            RoleLoadStats {
                replicas: 1,
                fresh_replicas: 1,
                running_total: 0,
                queued_total: 0,
                waiting_downstream_total: 0,
                self_active_total: 0,
                max_running_total: Some(64),
                pool_utilization: None,
            },
        );
        let states = evaluate_role_states(&stats, &edges, &stages, &roots, None);
        assert_eq!(states["decode"].0, "busy");
        assert_eq!(states["prefill"].0, "backpressured");
        assert_eq!(states["entry"].0, "idle");
    }

    #[test]
    fn ingress_holding_downstream_inflight_and_prestage_encoder_are_classified_as_backpressured() {
        let roles: BTreeSet<String> = ["entry", "vision_encoder", "llm_prefill", "llm"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let edges: BTreeSet<(String, String, String)> = [
            ("g".into(), "entry".into(), "vision_encoder".into()),
            ("g".into(), "vision_encoder".into(), "entry".into()),
            ("g".into(), "entry".into(), "llm_prefill".into()),
            ("g".into(), "llm_prefill".into(), "llm".into()),
            ("g".into(), "llm".into(), "entry".into()),
        ]
        .into_iter()
        .collect();
        let roots: BTreeSet<String> = ["entry".to_owned()].into_iter().collect();
        let stages = compute_pipeline_stages_with_roots(&roles, &edges, &roots);
        let mut stats = HashMap::new();
        stats.insert(
            "llm".into(),
            RoleLoadStats {
                replicas: 4,
                fresh_replicas: 4,
                running_total: 32,
                queued_total: 0,
                waiting_downstream_total: 0,
                self_active_total: 32,
                max_running_total: Some(32),
                pool_utilization: None,
            },
        );
        stats.insert(
            "llm_prefill".into(),
            RoleLoadStats {
                replicas: 2,
                fresh_replicas: 2,
                running_total: 8,
                queued_total: 0,
                waiting_downstream_total: 6,
                self_active_total: 2,
                max_running_total: Some(8),
                pool_utilization: None,
            },
        );
        stats.insert(
            "vision_encoder".into(),
            RoleLoadStats {
                replicas: 4,
                fresh_replicas: 4,
                running_total: 8,
                queued_total: 2,
                waiting_downstream_total: 5,
                self_active_total: 3,
                max_running_total: Some(8),
                pool_utilization: None,
            },
        );
        // Entry holds 64 running slots (40 executing in downstream + 24 waiting delivery) + 16 queued.
        stats.insert(
            "entry".into(),
            RoleLoadStats {
                replicas: 1,
                fresh_replicas: 1,
                running_total: 64,
                queued_total: 16,
                waiting_downstream_total: 24,
                self_active_total: 40,
                max_running_total: Some(64),
                pool_utilization: None,
            },
        );
        let scheduling = json!({
            "cache_affinity": {"max_busy_ratio": 0.85},
            "role_overrides": {"llm": {"max_busy_ratio": 0.90}}
        });
        let states = evaluate_role_states(&stats, &edges, &stages, &roots, Some(&scheduling));
        assert_eq!(states["llm"].0, "busy");
        assert_eq!(states["llm_prefill"].0, "backpressured");
        assert_eq!(states["vision_encoder"].0, "backpressured");
        assert_eq!(states["entry"].0, "backpressured");
    }

    #[test]
    fn extract_pool_utilization_ignores_non_kv_weight_and_tmp_pools() {
        let resources = json!({
            "weight_pool": {"kinds": ["weight"], "load": {"capacity": 100, "available": 0}},
            "tmp_pool": {"kinds": ["tmp"], "load": {"capacity": 100, "available": 5}},
            "kv_pool": {"kinds": ["kv"], "load": {"capacity": 100, "available": 70}}
        });
        let util = extract_pool_utilization(&resources).expect("kv pool utilization");
        assert!((util - 0.30).abs() < 1e-6);
    }

    #[test]
    fn plan_from_group_counts_scales_colocated_and_single_role_groups() {
        use crate::discovery::resource_operations::{
            ExecutionGroup, ManagedInstance, PlacementTemplate,
        };
        use crate::discovery::resource_plan::{
            InstanceVersion, ResourceVector,
        };
        let scope = ResourceScope {
            deployment_id: "dep".into(),
            resource_group: "rg".into(),
        };
        let mut instances = BTreeMap::new();
        let coloc_exec = ExecutionGroup {
            id: "omni_coloc:replica:0".into(),
            members: 2,
        };
        let dev0_key = r#"["node-1","accelerator","GPU",0]"#.to_owned();
        let dev1_key = r#"["node-1","accelerator","GPU",1]"#.to_owned();
        let dev0 = ResourceVector {
            quantities: [(dev0_key.clone(), 1)].into(),
        };
        let dev1 = ResourceVector {
            quantities: [(dev1_key.clone(), 1)].into(),
        };
        instances.insert(
            "thinker-0".into(),
            ManagedInstance {
                scope: scope.clone(),
                identity: InstanceVersion {
                    instance_id: "thinker-0".into(),
                    boot_id: "b1".into(),
                },
                role: "thinker".into(),
                resources: dev0.clone(),
                exclusive_resources: [dev0_key].into(),
                execution: Some(coloc_exec.clone()),
            },
        );
        instances.insert(
            "talker-0".into(),
            ManagedInstance {
                scope: scope.clone(),
                identity: InstanceVersion {
                    instance_id: "talker-0".into(),
                    boot_id: "b2".into(),
                },
                role: "talker".into(),
                resources: dev1.clone(),
                exclusive_resources: [dev1_key].into(),
                execution: Some(coloc_exec),
            },
        );
        let mut templates = BTreeMap::new();
        templates.insert(
            "decode".into(),
            PlacementTemplate::SingleNode {
                cpu_microcores: 0,
                accelerator_kind: Some("GPU".into()),
                accelerator_count: 1,
            },
        );
        let inv = DeploymentInventory {
            scope,
            version: 1,
            instances,
            templates,
        };
        let mut targets = BTreeMap::new();
        targets.insert("omni_coloc".into(), 0);
        targets.insert("decode".into(), 2);
        let plan = plan_from_group_counts(&inv, &targets, 120).unwrap();
        assert_eq!(plan.remove.len(), 2);
        assert_eq!(plan.add.len(), 2);
        assert!(plan.add.iter().all(|d| d.role == "decode"));
    }

    #[test]
    fn extract_pool_utilization_skips_incomplete_pools_and_keeps_valid_kv_util() {
        let resources = json!({
            "metadata_only": {"kinds": ["tmp"]},
            "kv_pool": {"kinds": ["kv"], "load": {"capacity": 100, "available": 15}},
            "broken_pool": {"load": {"capacity": "bad"}}
        });
        let util = extract_pool_utilization(&resources).expect("valid kv pool utilization");
        assert!((util - 0.85).abs() < 1e-6);
    }

    #[test]
    fn extract_pool_utilization_prefers_effective_available_over_raw_available() {
        let resources = json!({
            "kv_pool": {
                "kinds": ["kv"],
                "load": {"capacity": 100, "available": 0, "effective_available": 80}
            }
        });
        let util = extract_pool_utilization(&resources).expect("effective kv util");
        assert!((util - 0.20).abs() < 1e-6);
    }

    #[test]
    fn plan_from_target_counts_counts_only_target_role_in_multirole_execution_groups() {
        use crate::discovery::resource_operations::{
            ExecutionGroup, ManagedInstance, PlacementTemplate,
        };
        use crate::discovery::resource_plan::{InstanceVersion, ResourceVector};
        let scope = ResourceScope {
            deployment_id: "dep".into(),
            resource_group: "rg".into(),
        };
        let mut instances = BTreeMap::new();
        for replica in 0..2 {
            let exec = ExecutionGroup {
                id: format!("coloc:replica:{replica}"),
                members: 2,
            };
            let dev_a = format!(r#"["node-1","accelerator","GPU",{}]"#, replica * 2);
            let dev_b = format!(r#"["node-1","accelerator","GPU",{}]"#, replica * 2 + 1);
            instances.insert(
                format!("thinker-{replica}"),
                ManagedInstance {
                    scope: scope.clone(),
                    identity: InstanceVersion {
                        instance_id: format!("thinker-{replica}"),
                        boot_id: format!("bt-{replica}"),
                    },
                    role: "thinker".into(),
                    resources: ResourceVector {
                        quantities: [(dev_a.clone(), 1)].into(),
                    },
                    exclusive_resources: [dev_a].into(),
                    execution: Some(exec.clone()),
                },
            );
            instances.insert(
                format!("talker-{replica}"),
                ManagedInstance {
                    scope: scope.clone(),
                    identity: InstanceVersion {
                        instance_id: format!("talker-{replica}"),
                        boot_id: format!("bk-{replica}"),
                    },
                    role: "talker".into(),
                    resources: ResourceVector {
                        quantities: [(dev_b.clone(), 1)].into(),
                    },
                    exclusive_resources: [dev_b].into(),
                    execution: Some(exec),
                },
            );
        }
        let mut templates = BTreeMap::new();
        templates.insert(
            "decode".into(),
            PlacementTemplate::SingleNode {
                cpu_microcores: 0,
                accelerator_kind: Some("GPU".into()),
                accelerator_count: 1,
            },
        );
        let inv = DeploymentInventory {
            scope,
            version: 1,
            instances,
            templates,
        };
        // Ask to drop both thinkers (2 -> 0) and convert all 4 freed GPUs to decode.
        // Previously, removing replica 1's thinker + talker incremented `removed` twice
        // and stopped early after removing only 1 thinker!
        let mut targets = BTreeMap::new();
        targets.insert("thinker".into(), 0);
        targets.insert("decode".into(), 4);
        let plan = plan_from_target_counts(&inv, &targets, 30).unwrap();
        assert_eq!(plan.remove.len(), 4);
        assert_eq!(plan.add.len(), 4);
    }

    #[test]
    fn snapshot_exposes_uncollapsed_interface_dag_and_per_interface_metadata() {
        use crate::graph::{
            compiler::compile_graph,
            model::{Dependency, Node, StrategyInfo, StructuredGraph},
        };
        let mut graph = StructuredGraph::default();
        let mut gc = Node::graph_call(
            "entry",
            "run",
            vec![vec![Dependency::external("req")]],
        );
        gc.wait_outputs_or = vec![vec![Dependency::new("worker.interface.step2", "out", "out")]];
        graph.graph_call_nodes.insert(gc.full_name(), gc);

        let mut parse = Node::interface(
            "entry",
            "parse",
            vec![vec![Dependency::new("entry.graph_call.run", "req", "req")]],
        );
        parse.outputs.insert(0, ("parsed".into(), vec!["encoder.interface.meta".into(), "entry.interface.route".into()]));
        graph.interface_nodes.insert(parse.full_name(), parse);

        let mut enc_meta = Node::interface(
            "encoder",
            "meta",
            vec![vec![Dependency::new("entry.interface.parse", "parsed", "asset_key")]],
        );
        enc_meta.load_balance = Some(StrategyInfo {
            name: "KeyedLoadBalance".into(),
            details: [("input_key_name".into(), json!("asset_key"))].into_iter().collect(),
        });
        enc_meta.outputs.insert(0, ("meta_out".into(), vec!["encoder.interface.encode".into()]));
        graph.interface_nodes.insert(enc_meta.full_name(), enc_meta);

        let mut enc_run = Node::interface(
            "encoder",
            "encode",
            vec![vec![Dependency::new("encoder.interface.meta", "meta_out", "asset_key")]],
        );
        enc_run.load_balance = Some(StrategyInfo {
            name: "KeyedLoadBalance".into(),
            details: [("input_key_name".into(), json!("asset_key"))].into_iter().collect(),
        });
        enc_run.outputs.insert(0, ("emb".into(), vec!["entry.interface.route".into()]));
        graph.interface_nodes.insert(enc_run.full_name(), enc_run);

        let mut route = Node::interface(
            "entry",
            "route",
            vec![vec![
                Dependency::new("entry.interface.parse", "parsed", "parsed"),
                Dependency::new("encoder.interface.encode", "emb", "emb"),
            ]],
        );
        route.config.insert("primary_role".into(), json!("worker"));
        route.config.insert("secondary_role".into(), json!("worker_alt"));
        route.config.insert("secondary_dispatch".into(), json!(true));
        route.outputs.insert(0, ("routed".into(), vec!["worker.interface.step1".into()]));
        graph.interface_nodes.insert(route.full_name(), route);

        let mut w1 = Node::interface(
            "worker",
            "step1",
            vec![vec![Dependency::new("entry.interface.route", "routed", "routed")]],
        );
        w1.load_balance = Some(StrategyInfo {
            name: "SessionLoadBalance".into(),
            details: [("session_ttl_seconds".into(), json!(0))].into_iter().collect(),
        });
        w1.outputs.insert(0, ("mid".into(), vec!["mid.interface.transform".into()]));
        graph.interface_nodes.insert(w1.full_name(), w1);

        let mut mid = Node::interface(
            "mid",
            "transform",
            vec![vec![Dependency::new("worker.interface.step1", "mid", "mid")]],
        );
        mid.outputs.insert(0, ("done".into(), vec!["worker.interface.step2".into()]));
        graph.interface_nodes.insert(mid.full_name(), mid);

        let mut w2 = Node::interface(
            "worker",
            "step2",
            vec![vec![Dependency::new("mid.interface.transform", "done", "done")]],
        );
        w2.outputs.insert(0, ("out".into(), vec!["entry.graph_call.run".into()]));
        graph.interface_nodes.insert(w2.full_name(), w2);

        let compiled = Arc::new(compile_graph(&graph).expect("compile graph"));
        let mut graphs = HashMap::new();
        graphs.insert("run".into(), compiled);

        let scheduling = json!({
            "cache_affinity": {"max_busy_ratio": 0.85},
            "role_overrides": {"worker": {"max_busy_ratio": 0.80}},
            "interface_overrides": {"worker.interface.step1": {"max_busy_ratio": 0.70}}
        });
        assert!((resolve_role_busy_threshold("worker", Some(&scheduling)) - 0.70).abs() < 1e-6);

        let snap = snapshot_with_scheduling(&graphs, &RoleInventory::new(), 100.0, false, vec![], Some(scheduling));
        let ifaces = snap["interfaces"].as_array().expect("interfaces array");
        assert_eq!(ifaces.len(), 7);
        let by_id: HashMap<&str, &Value> = ifaces
            .iter()
            .map(|row| (row["id"].as_str().unwrap(), row))
            .collect();
        assert!(!by_id.contains_key("entry.graph_call.run"));
        assert_eq!(by_id["entry.interface.parse"]["stage"], 0);
        assert_eq!(by_id["entry.interface.parse"]["is_ingress"], true);
        assert_eq!(by_id["entry.interface.parse"]["is_local_only"], true);
        assert_eq!(by_id["encoder.interface.meta"]["stage"], 1);
        assert_eq!(by_id["encoder.interface.encode"]["stage"], 2);
        assert_eq!(by_id["entry.interface.route"]["stage"], 3);
        assert_eq!(by_id["worker.interface.step1"]["stage"], 4);
        assert_eq!(by_id["mid.interface.transform"]["stage"], 5);
        assert_eq!(by_id["mid.interface.transform"]["has_non_ingress_upstream"], true);
        assert_eq!(by_id["worker.interface.step2"]["stage"], 6);

        assert_eq!(by_id["entry.interface.route"]["has_branch_routing"], true);
        assert_eq!(by_id["entry.interface.parse"]["has_branch_routing"], false);
        assert_eq!(by_id["worker.interface.step2"]["emits_graph_output"], true);
        assert_eq!(by_id["encoder.interface.meta"]["load_balance_label"], "KeyedLoadBalance(asset_key)");
        assert_eq!(by_id["worker.interface.step1"]["load_balance_label"], "SessionLoadBalance(ttl=0s)");

        let iface_edges = snap["interface_edges"].as_array().expect("interface_edges");
        assert!(iface_edges.iter().all(|e| e["signal_kind"] == DATA_FORWARD));
        assert!(iface_edges.iter().all(|e| e["source"] != "entry.graph_call.run" && e["target"] != "entry.graph_call.run"));
    }
}
