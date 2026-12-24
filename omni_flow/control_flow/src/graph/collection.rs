//! Cross-graph identity/ref validation and role startup metadata.
use super::compiler::CompileError;
use super::model::StructuredGraph;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Old parser reachability uses output consumers and reverse inputs only.
/// Wait/finish dependencies do not independently introduce reachability edges.
use super::topology::reachable_for_role_interface as reachable_nodes;
fn parameter_names(parameters: &[Value]) -> Vec<String> {
    parameters
        .iter()
        .filter_map(|parameter| {
            parameter
                .get("name")
                .and_then(Value::as_str)
                .filter(|name| !name.is_empty())
                .map(str::to_owned)
        })
        .collect()
}
/// Explicit per-role directional subscription declaration for a `GlobalParameters`:
/// declares which roles are upstream (`reverse`/`below_l1`), downstream
/// (`forward`/`highest`), or symmetric peers (`peer`/`highest`) relative to a
/// given role. Can be authored directly on `GlobalParameters(topology=...)` or
/// synthesized from the compiled graph, and overridden dynamically at runtime
/// by ingress/routing nodes (e.g. Entry).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RoleSubscriptionRelations {
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub upstream: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub downstream: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub peers: BTreeSet<String>,
}

impl RoleSubscriptionRelations {
    pub fn is_empty(&self) -> bool {
        self.upstream.is_empty() && self.downstream.is_empty() && self.peers.is_empty()
    }

    pub fn direction_for(&self, role: &str) -> Option<&'static str> {
        if self.downstream.contains(role) {
            Some("forward")
        } else if self.upstream.contains(role) {
            Some("reverse")
        } else if self.peers.contains(role) {
            Some("peer")
        } else {
            None
        }
    }

    pub fn all_roles(&self) -> BTreeSet<String> {
        self.upstream
            .iter()
            .chain(self.downstream.iter())
            .chain(self.peers.iter())
            .cloned()
            .collect()
    }
}

fn parse_role_list(
    parameter_name: &str,
    role_key: &str,
    field: &str,
    value: &Value,
) -> std::result::Result<BTreeSet<String>, CompileError> {
    let list = value.as_array().ok_or_else(|| {
        CompileError::Graph(format!(
            "global parameter {parameter_name:?}: topology[{role_key:?}].{field} must be a list of role names"
        ))
    })?;
    let mut out = BTreeSet::new();
    for item in list {
        let role = item
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                CompileError::Graph(format!(
                    "global parameter {parameter_name:?}: invalid role in topology[{role_key:?}].{field}"
                ))
            })?;
        out.insert(role.to_owned());
    }
    Ok(out)
}

/// Parse optional explicit `topology` declarations from `GlobalParameters(..., topology={role: {"upstream": [...], "downstream": [...], "peers": [...]}})`.
/// Returns `parameter_name -> role_name -> RoleSubscriptionRelations`.
pub fn parameter_declared_topology(
    graph: &StructuredGraph,
) -> std::result::Result<BTreeMap<String, BTreeMap<String, RoleSubscriptionRelations>>, CompileError>
{
    let mut declared = BTreeMap::<String, BTreeMap<String, RoleSubscriptionRelations>>::new();
    for parameter in graph
        .global_parameters
        .iter()
        .chain(graph.interface_nodes.values().flat_map(|n| n.global_parameters.iter()))
    {
        let Some(name) = parameter.get("name").and_then(Value::as_str) else {
            continue;
        };
        let params = parameter.get("params").unwrap_or(parameter);
        let Some(value) = params.get("topology").filter(|v| !v.is_null()) else {
            continue;
        };
        let map = value.as_object().ok_or_else(|| {
            CompileError::Graph(format!(
                "global parameter {name:?}: topology must be a mapping of role -> {{upstream, downstream, peers}}"
            ))
        })?;
        let mut parsed = BTreeMap::<String, RoleSubscriptionRelations>::new();
        for (role_key, entry) in map {
            if role_key.is_empty() {
                return Err(CompileError::Graph(format!(
                    "global parameter {name:?}: topology role key cannot be empty"
                )));
            }
            let obj = entry.as_object().ok_or_else(|| {
                CompileError::Graph(format!(
                    "global parameter {name:?}: topology[{role_key:?}] must be an object"
                ))
            })?;
            let mut rel = RoleSubscriptionRelations::default();
            if let Some(v) = obj.get("upstream").filter(|v| !v.is_null()) {
                rel.upstream = parse_role_list(name, role_key, "upstream", v)?;
            }
            if let Some(v) = obj.get("downstream").filter(|v| !v.is_null()) {
                rel.downstream = parse_role_list(name, role_key, "downstream", v)?;
            }
            if let Some(v) = obj.get("peers").filter(|v| !v.is_null()) {
                rel.peers = parse_role_list(name, role_key, "peers", v)?;
            }
            if rel.upstream.contains(role_key)
                || rel.downstream.contains(role_key)
                || rel.peers.contains(role_key)
            {
                return Err(CompileError::Graph(format!(
                    "global parameter {name:?}: topology[{role_key:?}] cannot reference itself"
                )));
            }
            for conflict in rel.upstream.intersection(&rel.downstream) {
                return Err(CompileError::Graph(format!(
                    "global parameter {name:?}: topology[{role_key:?}] lists role {conflict:?} in both upstream and downstream"
                )));
            }
            parsed.insert(role_key.clone(), rel);
        }
        if declared.get(name).is_some_and(|prev| prev != &parsed) {
            return Err(CompileError::Graph(format!(
                "global parameter {name:?}: conflicting topology declarations"
            )));
        }
        declared.insert(name.to_owned(), parsed);
    }
    Ok(declared)
}

/// A parameter has one logical subscriber roster, declared at its first
/// definition or inferred from all consumers. References do not invent owners.
pub fn parameter_subscriber_roles(graph:&StructuredGraph)->std::result::Result<BTreeMap<String,BTreeSet<String>>,CompileError> {
    let mut consumers=BTreeMap::<String,BTreeSet<String>>::new();
    for node in graph.interface_nodes.values().chain(graph.graph_call_nodes.values()) {
        for name in parameter_names(&node.global_parameters) {consumers.entry(name).or_default().insert(node.role.clone());}
    }
    let mut declared=BTreeMap::<String,BTreeSet<String>>::new();
    for parameter in graph.global_parameters.iter().chain(graph.interface_nodes.values().flat_map(|n|n.global_parameters.iter())) {
        let Some(name)=parameter.get("name").and_then(Value::as_str) else {continue;};
        let params=parameter.get("params").unwrap_or(parameter);
        let Some(value)=params.get("subscribers").filter(|v|!v.is_null()) else {continue;};
        let list=value.as_array().ok_or_else(||CompileError::Graph(format!("global parameter {name:?}: subscribers must be role names")))?;
        let mut roles=BTreeSet::new();
        for value in list {
            let role=value.as_str().filter(|s|!s.is_empty()).ok_or_else(||CompileError::Graph(format!("global parameter {name:?}: invalid subscriber")))?;
            roles.insert(role.into());
        }
        if declared.get(name).is_some_and(|previous|previous!=&roles) {
            return Err(CompileError::Graph(format!("global parameter {name:?}: conflicting subscriber declarations")));
        }
        declared.insert(name.into(),roles);
    }
    for (name,roles) in declared {
        if consumers.get(&name).is_some_and(|required|!required.is_subset(&roles)) {
            return Err(CompileError::Graph(format!("global parameter {name:?}: subscribers omit a consuming role")));
        }
        consumers.insert(name,roles);
    }
    for (name, topology) in parameter_declared_topology(graph)? {
        let entry = consumers.entry(name).or_default();
        for (role, rel) in topology {
            entry.insert(role);
            entry.extend(rel.all_roles());
        }
    }
    Ok(consumers)
}

pub fn reachable_global_param_groups(
    graph: &StructuredGraph,
    role: &str,
    interface: &str,
) -> Vec<(Vec<String>, Vec<String>)> {
    let mut usage = BTreeMap::<String, BTreeSet<String>>::new();
    for name in reachable_nodes(graph, role, interface) {
        let Some(node) = graph.interface_nodes.get(&name) else {
            continue;
        };
        for parameter in parameter_names(&node.global_parameters) {
            let consumers = usage.entry(parameter).or_default();
            if !node.role.is_empty() {
                consumers.insert(node.role.clone());
            }
        }
    }
    // Keep actual reachable consumers scoped to this graph call. The complete
    // potential roster is carried separately by parameter_subscriber_roles.
    let mut groups = BTreeMap::<Vec<String>, Vec<String>>::new();
    for (parameter, consumers) in usage {
        groups
            .entry(consumers.into_iter().collect())
            .or_default()
            .push(parameter);
    }
    groups
        .into_iter()
        .map(|(roles, names)| (names, roles))
        .collect()
}
pub type ReachableParameters = (Vec<String>, Vec<(String, String, Vec<String>)>);
pub fn reachable_nodes_for_graph_call(
    graph: &StructuredGraph,
    role: &str,
    interface: &str,
) -> ReachableParameters {
    let mut parameters = BTreeSet::new();
    let mut session_nodes = vec![];
    for name in reachable_nodes(graph, role, interface) {
        let Some(node) = graph.interface_nodes.get(&name) else {
            continue;
        };
        let names = parameter_names(&node.global_parameters);
        parameters.extend(names.iter().cloned());
        if node.load_balance.as_ref().is_some_and(|strategy| {
            strategy
                .details
                .get("keep_sequential_order")
                .is_some_and(truthy)
        }) {
            session_nodes.push((node.role.clone(), node.interface_name.clone(), names));
        }
    }
    (parameters.into_iter().collect(), session_nodes)
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundGlobalParameters {
    pub names: BTreeSet<String>,
    pub equivalents: BTreeMap<String, String>,
}
use crate::support::value::python_truthy as truthy;
pub fn bound_global_parameters(
    graphs: &IndexMap<String, StructuredGraph>,
    role: &str,
) -> std::result::Result<BoundGlobalParameters, CompileError> {
    let mut definitions = BTreeMap::<String, &Value>::new();
    for graph in graphs.values() {
        for parameter in &graph.global_parameters {
            let Some(name) = parameter
                .get("name")
                .and_then(Value::as_str)
                .filter(|name| !name.is_empty())
            else {
                continue;
            };
            let Some(params) = parameter.get("params").filter(|params| !params.is_null()) else {
                continue;
            };
            if params.get("is_ref").is_some_and(truthy) {
                continue;
            }
            if definitions.insert(name.into(), params).is_some() {
                return Err(CompileError::Graph(format!(
                    "global parameter {name:?} has multiple definitions"
                )));
            }
        }
    }
    let mut output = BoundGlobalParameters {
        names: BTreeSet::new(),
        equivalents: BTreeMap::new(),
    };
    for graph in graphs.values() {
        for node in graph.all_nodes.iter().filter(|node| node.role == role) {
            for parameter in &node.global_parameters {
                let Some(name) = parameter
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|name| !name.is_empty())
                else {
                    continue;
                };
                let params = definitions
                    .get(name)
                    .copied()
                    .or_else(|| parameter.get("params"))
                    .unwrap_or(&Value::Null);
                let equivalent = params
                    .get("equivalent")
                    .and_then(Value::as_str)
                    .filter(|value| !value.is_empty())
                    .unwrap_or(name);
                if let Some(previous) = output.equivalents.get(equivalent) {
                    if previous != name {
                        return Err(CompileError::Graph(format!("role {role:?} binds multiple global parameters equivalent to {equivalent:?}: {previous:?}, {name:?}")));
                    }
                }
                output.names.insert(name.into());
                output.equivalents.insert(equivalent.into(), name.into());
            }
        }
    }
    Ok(output)
}

pub fn derive_graph_id(graph: &StructuredGraph, path: &str) -> String {
    for node in &graph.all_nodes {
        let name = node.full_name();
        let parts: Vec<_> = name.split('.').collect();
        if parts.len() >= 3 && parts[1] == "graph_call" {
            return parts[2].into();
        }
    }
    let base = Path::new(if path.is_empty() { "graph" } else { path })
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("graph");
    let base = base.strip_suffix(".py").unwrap_or(base);
    if base.is_empty() {
        "graph".into()
    } else {
        base.into()
    }
}
pub fn build_name_to_gid(graphs: &IndexMap<String, StructuredGraph>) -> IndexMap<String, String> {
    let mut names = IndexMap::new();
    for (gid, graph) in graphs {
        for node in &graph.all_nodes {
            let name = node.full_name();
            let parts: Vec<_> = name.split('.').collect();
            if parts.len() >= 3 && parts[1] == "graph_call" {
                names.insert(parts[2].into(), gid.clone());
            }
        }
    }
    names
}
fn defined_gp_names(graph: &StructuredGraph) -> BTreeSet<String> {
    graph
        .global_parameters
        .iter()
        .filter(|parameter| {
            !parameter
                .get("params")
                .and_then(|params| params.get("is_ref"))
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
        })
        .filter_map(|parameter| {
            parameter
                .get("name")
                .and_then(serde_json::Value::as_str)
                .filter(|name| !name.is_empty())
                .map(String::from)
        })
        .collect()
}
/// Resolve the roster across graph references before compiling individual plans.
fn collection_subscribers(graphs:&IndexMap<String,StructuredGraph>)->std::result::Result<BTreeMap<String,BTreeSet<String>>,CompileError> {
    let mut combined=StructuredGraph::default();
    for (gid,graph) in graphs {
        combined.roles.extend(graph.roles.iter().cloned());
        combined.roles.extend(graph.role_launch_orders.keys().cloned());
        combined.global_parameters.extend(graph.global_parameters.clone());
        for (key,node) in graph.interface_nodes.iter().chain(graph.graph_call_nodes.iter()) {
            combined.interface_nodes.insert(format!("{gid}:{key}"),node.clone());
            combined.roles.push(node.role.clone());
        }
    }
    let roster=parameter_subscriber_roles(&combined)?;
    for (name,roles) in &roster {for role in roles {
        if !combined.roles.contains(role) {return Err(CompileError::Graph(format!("global parameter {name:?}: unknown subscriber role {role:?}")));}
    }}
    Ok(roster)
}

fn collection_topology(
    graphs: &IndexMap<String, StructuredGraph>,
) -> std::result::Result<
    BTreeMap<String, BTreeMap<String, RoleSubscriptionRelations>>,
    CompileError,
> {
    let mut combined = StructuredGraph::default();
    for (gid, graph) in graphs {
        combined.roles.extend(graph.roles.iter().cloned());
        combined.roles.extend(graph.role_launch_orders.keys().cloned());
        combined.global_parameters.extend(graph.global_parameters.clone());
        for (key, node) in graph.interface_nodes.iter().chain(graph.graph_call_nodes.iter()) {
            combined.interface_nodes.insert(format!("{gid}:{key}"), node.clone());
            combined.roles.push(node.role.clone());
        }
    }
    let topology = parameter_declared_topology(&combined)?;
    for (name, roles_map) in &topology {
        for (role, rel) in roles_map {
            if !combined.roles.contains(role) {
                return Err(CompileError::Graph(format!(
                    "global parameter {name:?}: unknown topology role {role:?}"
                )));
            }
            for other in rel.all_roles() {
                if !combined.roles.contains(&other) {
                    return Err(CompileError::Graph(format!(
                        "global parameter {name:?}: unknown topology neighbor role {other:?}"
                    )));
                }
            }
        }
    }
    Ok(topology)
}
pub fn validate_graphs(
    graphs: &IndexMap<String, StructuredGraph>,
) -> std::result::Result<(), CompileError> {
    collection_subscribers(graphs)?;
    for graph in graphs.values() {
        parameter_subscriber_roles(graph)?;
        for (key, node) in graph.nodes() {
            super::compiler::validate_input_routing(&key, node)?;
        }
    }
    if graphs.len() <= 1 {
        for (gid, graph) in graphs {
            let roles: BTreeSet<_> = graph.role_launch_orders.keys().cloned().collect();
            let gps = defined_gp_names(graph);
            let missing_roles: Vec<_> = graph.ref_role_names.difference(&roles).collect();
            let missing_gps: Vec<_> = graph.ref_global_parameter_names.difference(&gps).collect();
            let mut errors = Vec::new();
            if !missing_roles.is_empty() {
                errors.push(format!(
                    "RoleRef(s) without definition in graph {gid:?}: {missing_roles:?}"
                ));
            }
            if !missing_gps.is_empty() {
                errors.push(format!(
                    "GlobalParametersRef(s) without definition in graph {gid:?}: {missing_gps:?}"
                ));
            }
            if !errors.is_empty() {
                return Err(CompileError::Graph(format!(
                    "[graph-ref] {}",
                    errors.join("; ")
                )));
            }
        }
        return Ok(());
    }
    let mut role_owners = BTreeMap::<String, String>::new();
    let mut role_uses = BTreeMap::<String, Vec<String>>::new();
    for (gid, graph) in graphs {
        for role in graph
            .role_launch_orders
            .keys()
            .cloned()
            .collect::<BTreeSet<_>>()
        {
            if let Some(owner) = role_owners.get(&role).filter(|owner| *owner != gid) {
                return Err(CompileError::Graph(format!("[multi-graph] Role {role:?} is defined in multiple graphs: {owner:?} and {gid:?}. Only one graph may declare a Role; the others must use RoleRef() with the same variable name.")));
            }
            role_owners.insert(role, gid.clone());
        }
        for role in &graph.ref_role_names {
            role_uses.entry(role.clone()).or_default().push(gid.clone());
        }
    }
    let missing: Vec<_> = role_uses
        .keys()
        .filter(|role| !role_owners.contains_key(*role))
        .collect();
    if !missing.is_empty() {
        return Err(CompileError::Graph(format!(
            "[multi-graph] RoleRef(s) without a matching Role definition in any graph: {}",
            missing
                .iter()
                .map(|name| format!("{name:?} (used in {:?})", role_uses[*name]))
                .collect::<Vec<_>>()
                .join("; ")
        )));
    }
    let mut gp_owners = BTreeMap::<String, String>::new();
    let mut gp_uses = BTreeMap::<String, Vec<String>>::new();
    for (gid, graph) in graphs {
        for gp in defined_gp_names(graph) {
            if let Some(owner) = gp_owners.get(&gp).filter(|owner| *owner != gid) {
                return Err(CompileError::Graph(format!("[multi-graph] GlobalParameters {gp:?} is defined in multiple graphs: {owner:?} and {gid:?}. Only one graph may declare a GlobalParameters; the others must use GlobalParametersRef().")));
            }
            gp_owners.insert(gp, gid.clone());
        }
        for gp in &graph.ref_global_parameter_names {
            gp_uses.entry(gp.clone()).or_default().push(gid.clone());
        }
    }
    let missing: Vec<_> = gp_uses
        .keys()
        .filter(|gp| !gp_owners.contains_key(*gp))
        .collect();
    if !missing.is_empty() {
        return Err(CompileError::Graph(format!("[multi-graph] GlobalParametersRef(s) without a matching GlobalParameters definition in any graph: {}",missing.iter().map(|name|format!("{name:?} (used in {:?})",gp_uses[*name])).collect::<Vec<_>>().join("; "))));
    }
    let mut gc_owners = BTreeMap::<String, String>::new();
    for (gid, graph) in graphs {
        for node in &graph.all_nodes {
            let name = node.full_name();
            let parts: Vec<_> = name.split('.').collect();
            if parts.len() < 3 || parts[1] != "graph_call" {
                continue;
            }
            let call = parts[2];
            if let Some(owner) = gc_owners.get(call).filter(|owner| *owner != gid) {
                return Err(CompileError::Graph(format!("[multi-graph] duplicate graph_call name {call:?} in graphs {owner:?} and {gid:?}; graph_call names must be globally unique")));
            }
            gc_owners.insert(call.into(), gid.clone());
        }
    }
    let mut launch = BTreeMap::new();
    let mut barriers = BTreeMap::new();
    for (gid, graph) in graphs {
        for (role, order) in &graph.role_launch_orders {
            if let Some(previous) = launch.get(role).filter(|previous| *previous != order) {
                return Err(CompileError::Graph(format!("[multi-graph] role {role:?} launch_order mismatch: {previous} vs {order} (in graph {gid:?})")));
            }
            launch.insert(role.clone(), order.clone());
        }
        for (role, need) in &graph.role_needs_kv_pool_barrier {
            if let Some(previous) = barriers.get(role).filter(|previous| *previous != need) {
                return Err(CompileError::Graph(format!("[multi-graph] role {role:?} needs_kv_pool_barrier mismatch: {previous} vs {need} (in graph {gid:?})")));
            }
            barriers.insert(role.clone(), *need);
        }
    }
    Ok(())
}
pub fn assemble_graphs(
    graph_paths: Vec<(String, StructuredGraph)>,
    role_label: &str,
) -> std::result::Result<IndexMap<String, StructuredGraph>, CompileError> {
    if graph_paths.is_empty() {
        return Err(CompileError::Graph(format!(
            "[{role_label}] graph_path is empty"
        )));
    }
    let mut graphs = IndexMap::new();
    for (path, graph) in graph_paths {
        let gid = derive_graph_id(&graph, &path);
        if graphs.contains_key(&gid) {
            return Err(CompileError::Graph(format!("[{role_label}] graph_id collision {gid:?} from path {path:?}; two graphs share the same first graph_call name")));
        }
        graphs.insert(gid, graph);
    }
    validate_graphs(&graphs)?;
    let roster=collection_subscribers(&graphs)?;
    let declared_topology=collection_topology(&graphs)?;
    for graph in graphs.values_mut() {
        for parameter in graph.global_parameters.iter_mut()
            .chain(graph.interface_nodes.values_mut().flat_map(|n|n.global_parameters.iter_mut()))
            .chain(graph.graph_call_nodes.values_mut().flat_map(|n|n.global_parameters.iter_mut()))
            .chain(graph.all_nodes.iter_mut().flat_map(|n|n.global_parameters.iter_mut())) {
            let Some(roles)=parameter.get("name").and_then(Value::as_str).and_then(|name|roster.get(name)) else {continue;};
            let param_name = parameter.get("name").and_then(Value::as_str).map(str::to_owned);
            if let Some(params)=parameter.get_mut("params").and_then(Value::as_object_mut) {
                params.insert("subscribers".into(),serde_json::json!(roles));
                if let Some(topo) = param_name.as_deref().and_then(|n| declared_topology.get(n)) {
                    if !topo.is_empty() {
                        params.insert("topology".into(), serde_json::json!(topo));
                    }
                }
            }
        }
    }
    Ok(graphs)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoleFlags {
    pub launch_order: serde_json::Number,
    pub needs_kv_pool_barrier: bool,
    pub kv_pool_resources: BTreeSet<String>,
}
pub fn extract_role_flags(graph: &StructuredGraph) -> IndexMap<String, RoleFlags> {
    graph
        .role_launch_orders
        .iter()
        .map(|(role, order)| {
            let resources = graph
                .all_nodes
                .iter()
                .filter(|node| &node.role == role)
                .flat_map(|node| &node.global_parameters)
                .filter_map(|parameter| {
                    let params = parameter.get("params")?;
                    let resource = params
                        .get("name")
                        .and_then(serde_json::Value::as_str)
                        .filter(|name| !name.is_empty())
                        .or_else(|| parameter.get("name").and_then(serde_json::Value::as_str))?;
                    let equivalent = params
                        .get("equivalent")
                        .and_then(serde_json::Value::as_str)
                        .filter(|name| !name.is_empty())
                        .unwrap_or(resource);
                    if equivalent == "kv_cache" {
                        Some(resource.into())
                    } else {
                        None
                    }
                })
                .collect();
            (
                role.clone(),
                RoleFlags {
                    launch_order: order.clone(),
                    needs_kv_pool_barrier: graph
                        .role_needs_kv_pool_barrier
                        .get(role)
                        .copied()
                        .unwrap_or(false),
                    kv_pool_resources: resources,
                },
            )
        })
        .collect()
}
pub fn merge_role_flags(
    graphs: &IndexMap<String, StructuredGraph>,
) -> std::result::Result<IndexMap<String, RoleFlags>, CompileError> {
    let mut merged = IndexMap::<String, RoleFlags>::new();
    for (gid, graph) in graphs {
        for (role, flags) in extract_role_flags(graph) {
            if let Some(previous) = merged.get_mut(&role) {
                if previous.launch_order != flags.launch_order
                    || previous.needs_kv_pool_barrier != flags.needs_kv_pool_barrier
                {
                    return Err(CompileError::Graph(format!("[multi-graph] role {role:?} flags mismatch across graphs: existing={previous:?} new={flags:?} (graph={gid})")));
                }
                previous.kv_pool_resources.extend(flags.kv_pool_resources);
            } else {
                merged.insert(role, flags);
            }
        }
    }
    Ok(merged)
}

impl BoundGlobalParameters {
    /// Use the same resolved definitions as MM binding, restricted to this
    /// receiving interface rather than all interfaces on the role.
    pub fn admission_checks(&self,node:&crate::graph::Node)->(bool,bool) {
        let has=|equivalent:&str|self.equivalents.get(equivalent).is_some_and(|name|
            node.global_parameters.iter().any(|parameter|parameter.get("name").and_then(Value::as_str)==Some(name.as_str())));
        (has("history_info"),has("kv_cache"))
    }
}

#[cfg(test)]
mod admission_tests {
    use super::*;
    #[test]
    fn referenced_definitions_and_interface_scope_use_canonical_bindings() {
        let history=serde_json::json!({"name":"h","params":{"name":"h","equivalent":"history_info"}});
        let kv=serde_json::json!({"name":"k","params":{"name":"k","equivalent":"kv_cache"}});
        let mut h=crate::graph::Node::default();h.role="worker".into();h.interface_name="history".into();
        h.global_parameters=vec![serde_json::json!({"name":"h","params":{"is_ref":true}})];
        let mut k=h.clone();k.interface_name="kv".into();k.global_parameters=vec![kv.clone()];
        let mut graph=StructuredGraph::default();graph.global_parameters=vec![history,kv];
        graph.add_interface(h.clone());graph.add_interface(k.clone());
        let bound=bound_global_parameters(&IndexMap::from([("g".into(),graph)]),"worker").unwrap();
        assert_eq!(bound.admission_checks(&h),(true,false));
        assert_eq!(bound.admission_checks(&k),(false,true));
        h.global_parameters.extend(k.global_parameters);
        assert_eq!(bound.admission_checks(&h),(true,true));
        assert_eq!(bound.admission_checks(&crate::graph::Node::default()),(false,false));
    }

    #[test]
    fn parameter_declared_topology_rejects_self_reference_and_contradictory_directions() {
        let self_ref = serde_json::json!({
            "name": "kv",
            "params": {
                "topology": {
                    "prefill": {"downstream": ["prefill"]}
                }
            }
        });
        let mut graph = StructuredGraph::default();
        graph.global_parameters = vec![self_ref];
        let err = parameter_declared_topology(&graph).unwrap_err();
        assert!(err.to_string().contains("cannot reference itself"), "{err}");

        let conflict = serde_json::json!({
            "name": "kv",
            "params": {
                "topology": {
                    "prefill": {"upstream": ["decode"], "downstream": ["decode"]}
                }
            }
        });
        let mut graph2 = StructuredGraph::default();
        graph2.global_parameters = vec![conflict];
        let err2 = parameter_declared_topology(&graph2).unwrap_err();
        assert!(err2.to_string().contains("both upstream and downstream"), "{err2}");
    }
}
