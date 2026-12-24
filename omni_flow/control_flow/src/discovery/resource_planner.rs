//! Dynamic role / resource-group conversion planner and HTTP control endpoints.
//!
//! Synthesizes validated `ResourcePlan` mutations against the authoritative
//! `DeploymentInventory` and serves `core.resources.convert` and
//! `core.resources.operations`.

use super::{
    resource_operations::{DeploymentInventory, ResourceOperations, ResourceScope},
    resource_plan::{DrainPolicy, ReleaseCandidate, ResourcePlan, StartDemand},
    version::VersionState,
    ServiceRegistry,
};
use crate::{
    extensions::{ExecutionContract, HttpImplementation, Implementation, Registry},
    transport::http::{Exchange, Handler},
    Result,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

pub(crate) async fn send_json(exchange: &Exchange, status: u16, body: &Value) -> std::io::Result<()> {
    exchange.start(
        status,
        vec![
            ("content-type".into(), "application/json".into()),
            ("cache-control".into(), "no-store".into()),
        ],
    )?;
    exchange
        .write(hyper::body::Bytes::from(serde_json::to_vec(body)?))
        .await?;
    exchange.finish().await
}

#[derive(Debug, Deserialize)]
struct ConvertRequest {
    #[serde(default)]
    scope: Option<ResourceScope>,
    #[serde(default)]
    service_version: Option<u64>,
    #[serde(default)]
    operation_id: Option<String>,
    #[serde(default)]
    target_counts: BTreeMap<String, usize>,
    /// Preferred resource-group replica scaling targets: `resource_group_name -> target_replicas`.
    #[serde(default)]
    target_group_counts: BTreeMap<String, usize>,
    #[serde(default)]
    plan: Option<ResourcePlan>,
    #[serde(default)]
    quiet_period_seconds: Option<u64>,
}

fn parse_execution_group_key(exec_id: &str, role: &str) -> (String, String) {
    if let Some((prefix, suffix)) = exec_id.split_once(":replica:") {
        let mut parts = suffix.rsplitn(3, '_');
        if let (Some(rep_idx), Some(grp_idx), Some(dep_group)) =
            (parts.next(), parts.next(), parts.next())
        {
            if !dep_group.is_empty()
                && !grp_idx.is_empty()
                && !rep_idx.is_empty()
                && grp_idx.bytes().all(|b| b.is_ascii_digit())
                && rep_idx.bytes().all(|b| b.is_ascii_digit())
            {
                return (dep_group.to_owned(), format!("{dep_group}:{grp_idx}"));
            }
        }
        if !prefix.is_empty() {
            return (prefix.to_owned(), exec_id.to_owned());
        }
    }
    (role.to_owned(), exec_id.to_owned())
}

fn template_demand_rank(
    inventory: &DeploymentInventory,
    role: &str,
) -> (u32, u64) {
    match inventory.templates.get(role) {
        Some(super::resource_operations::PlacementTemplate::SingleNode {
            cpu_microcores,
            accelerator_count,
            ..
        }) => (*accelerator_count, *cpu_microcores),
        _ => (0, 0),
    }
}

/// Synthesize a validated `ResourcePlan` from desired role replica counts
/// against the authoritative `DeploymentInventory`.
///
/// Selects whole execution groups to remove from roles whose current count
/// exceeds `target_counts`, and assigns their freed physical resources to
/// roles whose current count is below `target_counts`.
pub fn plan_from_target_counts(
    inventory: &DeploymentInventory,
    target_counts: &BTreeMap<String, usize>,
    quiet_period_seconds: u64,
) -> std::result::Result<ResourcePlan, String> {
    inventory.validate().map_err(|e| e.to_string())?;
    let mut by_role: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (id, member) in &inventory.instances {
        by_role.entry(member.role.clone()).or_default().push(id.clone());
    }
    for ids in by_role.values_mut() {
        ids.sort();
    }

    let mut remove_ids: BTreeSet<String> = BTreeSet::new();
    for (role, target) in target_counts {
        let current = by_role.get(role).map(Vec::len).unwrap_or(0);
        if current > *target {
            let to_remove = current - *target;
            let ids = &by_role[role];
            let mut removed = ids.iter().filter(|id| remove_ids.contains(*id)).count();
            for id in ids.iter().rev() {
                if removed >= to_remove {
                    break;
                }
                if remove_ids.contains(id) {
                    continue;
                }
                let member = &inventory.instances[id];
                if let Some(group) = &member.execution {
                    for (other_id, other) in &inventory.instances {
                        if other
                            .execution
                            .as_ref()
                            .is_some_and(|g| g.id == group.id)
                        {
                            if remove_ids.insert(other_id.clone()) && other.role == *role {
                                removed += 1;
                            }
                        }
                    }
                } else if remove_ids.insert(id.clone()) {
                    removed += 1;
                }
            }
        }
    }

    if remove_ids.is_empty() {
        return Err("target_counts does not release any managed instance".into());
    }

    let mut remove = Vec::new();
    let mut freed_slots = Vec::new();
    for id in &remove_ids {
        let member = &inventory.instances[id];
        remove.push(ReleaseCandidate {
            instance: member.identity.clone(),
            resources: member.resources.clone(),
        });
        freed_slots.push(member.resources.clone());
    }

    let mut add = Vec::new();
    let mut add_roles: Vec<String> = Vec::new();
    for (role, target) in target_counts {
        let retained = by_role
            .get(role)
            .map(|ids| ids.iter().filter(|id| !remove_ids.contains(*id)).count())
            .unwrap_or(0);
        if *target > retained {
            let needed = *target - retained;
            for _ in 0..needed {
                add_roles.push(role.clone());
            }
        }
    }
    // First-Fit Decreasing: allocate wider accelerator/CPU templates first so
    // smaller templates do not fragment multi-accelerator nodes needed by larger TP roles.
    add_roles.sort_by(|a, b| {
        template_demand_rank(inventory, b)
            .cmp(&template_demand_rank(inventory, a))
            .then_with(|| a.cmp(b))
    });
    let mut node_pool = NodeResourcePool::from_slots(&freed_slots);
    for role in add_roles {
        let template = inventory
            .templates
            .get(&role)
            .ok_or_else(|| format!("no placement template registered for role '{role}'"))?;
        let resources = if let Some(pos) = freed_slots.iter().position(|res| template.matches(res)) {
            let exact = freed_slots.remove(pos);
            node_pool.consume_vector(&exact);
            exact
        } else if let Some(allocated) = node_pool.allocate_for_template(template) {
            freed_slots.clear();
            allocated
        } else {
            return Err(format!(
                "no released physical resource matches template for role '{role}'"
            ));
        };
        add.push(StartDemand { role, resources });
    }

    let plan = ResourcePlan {
        inventory_version: inventory.version,
        drain_policy: DrainPolicy {
            quiet_period_seconds,
        },
        remove,
        add,
    };
    inventory.validate_plan(&plan).map_err(|e| e.to_string())?;
    Ok(plan)
}

/// Synthesize a validated `ResourcePlan` from desired `resource_group` replica
/// counts (`resource_group_name -> target_replicas`).
pub fn validate_group_count_bounds(
    inventory: &DeploymentInventory,
    target_group_counts: &BTreeMap<String, usize>,
    policy: &super::cluster_scheduler::ClusterAllocationPolicy,
) -> std::result::Result<(), String> {
    let mut replicas_by_group: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (id, member) in &inventory.instances {
        let (group_name, replica_key) = if let Some(exec) = &member.execution {
            parse_execution_group_key(&exec.id, &member.role)
        } else {
            (member.role.clone(), id.clone())
        };
        replicas_by_group
            .entry(group_name)
            .or_default()
            .insert(replica_key);
    }
    for (group_name, &target) in target_group_counts {
        let Some(spec) = policy.groups.iter().find(|entry| entry.group_name == *group_name) else {
            continue;
        };
        let current = replicas_by_group
            .get(group_name)
            .map(BTreeSet::len)
            .unwrap_or(0);
        if target < spec.min_group_count && target < current {
            return Err(format!(
                "resource group '{group_name}' cannot scale below min_group_count ({})",
                spec.min_group_count
            ));
        }
        if let Some(max_count) = spec.max_group_count {
            if target > max_count && target > current {
                return Err(format!(
                    "resource group '{group_name}' cannot exceed max_group_count ({max_count})"
                ));
            }
        }
    }
    Ok(())
}

pub fn plan_from_group_counts(
    inventory: &DeploymentInventory,
    target_group_counts: &BTreeMap<String, usize>,
    quiet_period_seconds: u64,
) -> std::result::Result<ResourcePlan, String> {
    inventory.validate().map_err(|e| e.to_string())?;
    let mut replicas_by_group: BTreeMap<String, BTreeMap<String, Vec<String>>> = BTreeMap::new();
    for (id, member) in &inventory.instances {
        let (group_name, replica_key) = if let Some(exec) = &member.execution {
            parse_execution_group_key(&exec.id, &member.role)
        } else {
            (member.role.clone(), id.clone())
        };
        replicas_by_group
            .entry(group_name)
            .or_default()
            .entry(replica_key)
            .or_default()
            .push(id.clone());
    }

    let mut remove_ids: BTreeSet<String> = BTreeSet::new();
    for (group_name, target) in target_group_counts {
        let Some(replicas) = replicas_by_group.get(group_name) else {
            continue;
        };
        let current = replicas.len();
        if current > *target {
            let to_remove = current - *target;
            for (_replica_key, member_ids) in replicas.iter().rev().take(to_remove) {
                for id in member_ids {
                    remove_ids.insert(id.clone());
                }
            }
        }
    }
    if remove_ids.is_empty() {
        return Err("target_group_counts does not release any managed resource group replica".into());
    }

    let mut remove = Vec::new();
    let mut freed_slots = Vec::new();
    for id in &remove_ids {
        let member = &inventory.instances[id];
        remove.push(ReleaseCandidate {
            instance: member.identity.clone(),
            resources: member.resources.clone(),
        });
        freed_slots.push(member.resources.clone());
    }

    let mut add = Vec::new();
    let mut node_pool = NodeResourcePool::from_slots(&freed_slots);
    let mut add_demands: Vec<(String, String)> = Vec::new();
    for (group_name, target) in target_group_counts {
        let current = replicas_by_group.get(group_name).map(BTreeMap::len).unwrap_or(0);
        if *target > current {
            let needed = *target - current;
            let group_roles: Vec<String> = if let Some(replicas) = replicas_by_group.get(group_name)
            {
                if let Some((_rk, member_ids)) = replicas.iter().next() {
                    member_ids
                        .iter()
                        .map(|id| inventory.instances[id].role.clone())
                        .collect()
                } else {
                    resolve_zero_replica_group_roles(inventory, group_name)?
                }
            } else {
                resolve_zero_replica_group_roles(inventory, group_name)?
            };
            for _ in 0..needed {
                for role in &group_roles {
                    add_demands.push((group_name.clone(), role.clone()));
                }
            }
        }
    }
    add_demands.sort_by(|(ga, ra), (gb, rb)| {
        template_demand_rank(inventory, rb)
            .cmp(&template_demand_rank(inventory, ra))
            .then_with(|| ra.cmp(rb))
            .then_with(|| ga.cmp(gb))
    });
    for (group_name, role) in add_demands {
        let template = inventory.templates.get(&role).ok_or_else(|| {
            format!("no placement template registered for role '{role}' in group '{group_name}'")
        })?;
        let resources = if let Some(pos) = freed_slots.iter().position(|res| template.matches(res)) {
            let exact = freed_slots.remove(pos);
            node_pool.consume_vector(&exact);
            exact
        } else if let Some(allocated) = node_pool.allocate_for_template(template) {
            freed_slots.clear();
            allocated
        } else {
            return Err(format!(
                "no released physical resource matches template for role '{role}' in group '{group_name}'"
            ));
        };
        add.push(StartDemand { role, resources });
    }

    let plan = ResourcePlan {
        inventory_version: inventory.version,
        drain_policy: DrainPolicy {
            quiet_period_seconds,
        },
        remove,
        add,
    };
    inventory.validate_plan(&plan).map_err(|e| e.to_string())?;
    Ok(plan)
}

#[derive(Default)]
struct NodeFreeCapacity {
    cpu_microcores: u64,
    accelerators: BTreeMap<String, BTreeSet<u32>>,
}

#[derive(Default)]
struct NodeResourcePool {
    by_node: BTreeMap<String, NodeFreeCapacity>,
}

impl NodeResourcePool {
    fn from_slots(slots: &[super::resource_plan::ResourceVector]) -> Self {
        let mut pool = Self::default();
        for slot in slots {
            for (key, amount) in &slot.quantities {
                let Ok(fields) = serde_json::from_str::<Vec<Value>>(key) else {
                    continue;
                };
                let Some(node_id) = fields.first().and_then(Value::as_str).filter(|s| !s.is_empty()) else {
                    continue;
                };
                let entry = pool.by_node.entry(node_id.to_owned()).or_default();
                match fields.get(1).and_then(Value::as_str) {
                    Some("cpu_microcores") if fields.len() == 2 => {
                        entry.cpu_microcores = entry.cpu_microcores.saturating_add(*amount);
                    }
                    Some("accelerator") if fields.len() == 4 && *amount == 1 => {
                        if let (Some(kind), Some(dev)) = (
                            fields[2].as_str().filter(|s| !s.is_empty()),
                            fields[3].as_u64().and_then(|v| u32::try_from(v).ok()),
                        ) {
                            entry.accelerators.entry(kind.to_owned()).or_default().insert(dev);
                        }
                    }
                    _ => {}
                }
            }
        }
        pool
    }

    fn consume_vector(&mut self, slot: &super::resource_plan::ResourceVector) {
        for (key, amount) in &slot.quantities {
            let Ok(fields) = serde_json::from_str::<Vec<Value>>(key) else {
                continue;
            };
            let Some(node_id) = fields.first().and_then(Value::as_str) else {
                continue;
            };
            let Some(entry) = self.by_node.get_mut(node_id) else {
                continue;
            };
            match fields.get(1).and_then(Value::as_str) {
                Some("cpu_microcores") if fields.len() == 2 => {
                    entry.cpu_microcores = entry.cpu_microcores.saturating_sub(*amount);
                }
                Some("accelerator") if fields.len() == 4 && *amount == 1 => {
                    if let (Some(kind), Some(dev)) = (
                        fields[2].as_str(),
                        fields[3].as_u64().and_then(|v| u32::try_from(v).ok()),
                    ) {
                        if let Some(devs) = entry.accelerators.get_mut(kind) {
                            devs.remove(&dev);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn allocate_for_template(
        &mut self,
        template: &super::resource_operations::PlacementTemplate,
    ) -> Option<super::resource_plan::ResourceVector> {
        let super::resource_operations::PlacementTemplate::SingleNode {
            cpu_microcores,
            accelerator_kind,
            accelerator_count,
        } = template
        else {
            return None;
        };
        let needed_devs = *accelerator_count as usize;
        // Best-Fit: pick the node with the smallest sufficient remaining
        // accelerator/CPU capacity so wider nodes remain intact for larger TP roles.
        let mut candidate_nodes: Vec<(usize, u64, String)> = self
            .by_node
            .iter()
            .filter_map(|(nid, cap)| {
                if cap.cpu_microcores < *cpu_microcores {
                    return None;
                }
                let avail_devs = match accelerator_kind.as_deref() {
                    Some(kind) if needed_devs > 0 => {
                        let count = cap.accelerators.get(kind).map_or(0, BTreeSet::len);
                        if count < needed_devs {
                            return None;
                        }
                        count
                    }
                    _ => {
                        if needed_devs > 0 {
                            return None;
                        }
                        0
                    }
                };
                Some((avail_devs, cap.cpu_microcores, nid.clone()))
            })
            .collect();
        candidate_nodes.sort();
        let (_, _, picked_node) = candidate_nodes.into_iter().next()?;
        let cap = self.by_node.get_mut(&picked_node)?;
        let mut quantities = BTreeMap::new();
        if *cpu_microcores > 0 {
            cap.cpu_microcores = cap.cpu_microcores.saturating_sub(*cpu_microcores);
            let key = serde_json::to_string(&(&picked_node, "cpu_microcores")).ok()?;
            quantities.insert(key, *cpu_microcores);
        }
        if let Some(kind) = accelerator_kind.as_deref() {
            if needed_devs > 0 {
                let devs = cap.accelerators.get_mut(kind)?;
                let chosen: Vec<u32> = devs.iter().copied().take(needed_devs).collect();
                for dev in chosen {
                    devs.remove(&dev);
                    let key = serde_json::to_string(&(&picked_node, "accelerator", kind, dev)).ok()?;
                    quantities.insert(key, 1);
                }
            }
        }
        Some(super::resource_plan::ResourceVector { quantities })
    }
}

fn resolve_zero_replica_group_roles(
    inventory: &DeploymentInventory,
    group_name: &str,
) -> std::result::Result<Vec<String>, String> {
    if inventory.templates.contains_key(group_name) {
        return Ok(vec![group_name.to_owned()]);
    }
    let stem = group_name.strip_suffix("_group").unwrap_or(group_name);
    if inventory.templates.contains_key(stem) {
        return Ok(vec![stem.to_owned()]);
    }
    let matching: Vec<String> = inventory
        .templates
        .keys()
        .filter(|role| {
            role.as_str() == stem
                || role.ends_with(&format!("_{stem}"))
                || role.starts_with(&format!("{stem}_"))
        })
        .cloned()
        .collect();
    if matching.len() == 1 {
        return Ok(matching);
    }
    Err(format!(
        "cannot infer roles for 0-replica group '{group_name}'; register a role template or specify target_counts explicitly"
    ))
}

async fn resolve_operations_for_version(
    registry: &ServiceRegistry,
    service_version: Option<u64>,
    explicit_scope: Option<ResourceScope>,
) -> std::result::Result<ResourceOperations, String> {
    let scope = match explicit_scope {
        Some(scope) => scope,
        None => {
            let scopes = registry
                .list_resource_scopes_for_version_async(service_version)
                .await
                .map_err(|e| e.to_string())?;
            match scopes.len() {
                0 => return Err("no managed resource group registered in Redis".into()),
                1 => scopes.into_iter().next().unwrap(),
                _ => return Err("multiple resource groups exist; specify scope explicitly".into()),
            }
        }
    };
    registry
        .resource_operations_for_version(service_version, scope)
        .map_err(|e| e.to_string())
}

pub async fn resolve_operations_public(
    registry: &ServiceRegistry,
    explicit_scope: Option<ResourceScope>,
    explicit_version: Option<u64>,
) -> std::result::Result<ResourceOperations, String> {
    resolve_operations(registry, explicit_scope, explicit_version).await
}

pub(crate) async fn resolve_operations(
    registry: &ServiceRegistry,
    explicit_scope: Option<ResourceScope>,
    explicit_version: Option<u64>,
) -> std::result::Result<ResourceOperations, String> {
    let cluster_id = registry.resolve_cluster_namespace_async().await;
    if let Some(target_version) = explicit_version {
        if target_version == 0 {
            return Err("service_version must be >= 1".into());
        }
        if let Ok(vreg) = registry.version_registry(&cluster_id) {
            if let Ok(Some(record)) = vreg.get_version_async(target_version).await {
                if matches!(record.state, VersionState::Draining | VersionState::Retired) {
                    return Err(format!(
                        "cannot convert service version {target_version} in state '{}'",
                        record.state.as_str()
                    ));
                }
                let chosen_scope = explicit_scope.or(record.resource_scope);
                return resolve_operations_for_version(registry, Some(target_version), chosen_scope).await;
            }
        }
        return resolve_operations_for_version(registry, Some(target_version), explicit_scope).await;
    }

    if explicit_scope.is_none() {
        if let Ok(vreg) = registry.version_registry(&cluster_id) {
            if let Ok(Some(latest_ready)) = vreg.latest_ready_async().await {
                let chosen_scope = latest_ready.resource_scope;
                return resolve_operations_for_version(
                    registry,
                    Some(latest_ready.version),
                    chosen_scope,
                )
                .await;
            }
            if let Ok(versions) = vreg.list_versions_async().await {
                if !versions.is_empty() {
                    for candidate in versions
                        .into_iter()
                        .rev()
                        .filter(|v| v.state == VersionState::Starting)
                    {
                        if let Some(scope) = candidate.resource_scope {
                            return resolve_operations_for_version(
                                registry,
                                Some(candidate.version),
                                Some(scope),
                            )
                            .await;
                        }
                        if let Ok(scopes) = registry
                            .list_resource_scopes_for_version_async(Some(candidate.version))
                            .await
                        {
                            if scopes.len() == 1 {
                                return resolve_operations_for_version(
                                    registry,
                                    Some(candidate.version),
                                    scopes.into_iter().next(),
                                )
                                .await;
                            }
                        }
                    }
                    return Err("no active convertible service version registered in Redis".into());
                }
            }
        }
    }

    if let Some(local_ver) = registry.service_version() {
        if let Ok(vreg) = registry.version_registry(&cluster_id) {
            if let Ok(Some(record)) = vreg.get_version_async(local_ver).await {
                if matches!(record.state, VersionState::Draining | VersionState::Retired) {
                    return Err(format!(
                        "cannot convert service version {local_ver} in state '{}'",
                        record.state.as_str()
                    ));
                }
            }
        }
    }
    resolve_operations_for_version(registry, registry.service_version(), explicit_scope).await
}

pub(crate) async fn collect_scope_summaries_for_version(
    discovery: &ServiceRegistry,
    service_version: Option<u64>,
    scopes: Vec<ResourceScope>,
) -> (Vec<Value>, Vec<Value>) {
    let tasks = scopes.into_iter().map(|scope| {
        let discovery = discovery.clone();
        async move {
            match discovery.resource_operations_for_version(service_version, scope.clone()) {
                Ok(ops) => match ops.status_summary().await {
                    Ok(summary) => Ok(summary),
                    Err(error) => Err(json!({"scope": scope, "error": error.to_string()})),
                },
                Err(error) => Err(json!({"scope": scope, "error": error.to_string()})),
            }
        }
    });
    let mut summaries = Vec::new();
    let mut errors = Vec::new();
    for outcome in futures_util::future::join_all(tasks).await {
        match outcome {
            Ok(summary) => summaries.push(summary),
            Err(err) => errors.push(err),
        }
    }
    (summaries, errors)
}

pub(crate) async fn collect_scope_summaries(
    discovery: &ServiceRegistry,
    scopes: Vec<ResourceScope>,
) -> (Vec<Value>, Vec<Value>) {
    collect_scope_summaries_for_version(discovery, discovery.service_version(), scopes).await
}

async fn resolve_target_version_for_operations(
    discovery: &ServiceRegistry,
    explicit_version: Option<u64>,
) -> Option<u64> {
    if let Some(ver) = explicit_version.filter(|v| *v >= 1) {
        return Some(ver);
    }
    let cluster_id = discovery.resolve_cluster_namespace_async().await;
    if let Ok(vreg) = discovery.version_registry(&cluster_id) {
        if let Ok(Some(latest_ready)) = vreg.latest_ready_async().await {
            return Some(latest_ready.version);
        }
        if let Ok(versions) = vreg.list_versions_async().await {
            if let Some(active) = versions
                .into_iter()
                .rev()
                .find(|v| v.state != VersionState::Retired)
            {
                return Some(active.version);
            }
        }
    }
    discovery.service_version()
}

pub fn register(registry: &Registry) -> Result<()> {
    registry.register_with_context(
        "core.resources.convert",
        Arc::new(|_, context| {
            let discovery = context.discovery;
            let handler: Handler = Arc::new(move |request, exchange| {
                let discovery = discovery.clone();
                Box::pin(async move {
                    let Some(discovery) = discovery else {
                        return send_json(
                            &exchange,
                            503,
                            &json!({"success": false, "error": "resource conversion requires native discovery"}),
                        )
                        .await;
                    };
                    let body: ConvertRequest = match request.json {
                        Some(Ok(value)) => match serde_json::from_value(value) {
                            Ok(req) => req,
                            Err(err) => {
                                return send_json(
                                    &exchange,
                                    400,
                                    &json!({"success": false, "error": err.to_string()}),
                                )
                                .await;
                            }
                        },
                        Some(Err(err)) => {
                            return send_json(
                                &exchange,
                                400,
                                &json!({"success": false, "error": err}),
                            )
                            .await;
                        }
                        None => match serde_json::from_slice(&request.body) {
                            Ok(req) => req,
                            Err(err) => {
                                return send_json(
                                    &exchange,
                                    400,
                                    &json!({"success": false, "error": err.to_string()}),
                                )
                                .await;
                            }
                        },
                    };
                    let ops = match resolve_operations(&discovery, body.scope, body.service_version).await {
                        Ok(ops) => ops,
                        Err(err) => {
                            return send_json(
                                &exchange,
                                409,
                                &json!({"success": false, "error": err}),
                            )
                            .await;
                        }
                    };
                    let plan = match body.plan {
                        Some(plan) => plan,
                        None => {
                            let inv = match ops.inventory().await {
                                Ok(Some(inv)) => inv,
                                Ok(None) => {
                                    return send_json(
                                        &exchange,
                                        409,
                                        &json!({"success": false, "error": "deployment inventory unavailable"}),
                                    )
                                    .await;
                                }
                                Err(err) => {
                                    return send_json(
                                        &exchange,
                                        503,
                                        &json!({"success": false, "error": err.to_string()}),
                                    )
                                    .await;
                                }
                            };
                            let planned = if !body.target_group_counts.is_empty() {
                                let ns = discovery.resolve_cluster_namespace_async().await;
                                if let Ok(sched) = discovery.cluster_scheduler(ns) {
                                    if let Ok(Some(policy)) = sched.get_allocation_policy().await {
                                        if let Err(err) = validate_group_count_bounds(
                                            &inv,
                                            &body.target_group_counts,
                                            &policy,
                                        ) {
                                            return send_json(
                                                &exchange,
                                                400,
                                                &json!({"success": false, "error": err}),
                                            )
                                            .await;
                                        }
                                    }
                                }
                                plan_from_group_counts(
                                    &inv,
                                    &body.target_group_counts,
                                    body.quiet_period_seconds.unwrap_or(300),
                                )
                            } else {
                                plan_from_target_counts(
                                    &inv,
                                    &body.target_counts,
                                    body.quiet_period_seconds.unwrap_or(300),
                                )
                            };
                            match planned {
                                Ok(plan) => plan,
                                Err(err) => {
                                    return send_json(
                                        &exchange,
                                        400,
                                        &json!({"success": false, "error": err}),
                                    )
                                    .await;
                                }
                            }
                        }
                    };
                    let op_id = body
                        .operation_id
                        .filter(|id| !id.is_empty())
                        .unwrap_or_else(|| format!("conv-{}", crate::observability::unique_hex()));
                    match ops.submit(&op_id, plan).await {
                        Ok(operation) => {
                            send_json(
                                &exchange,
                                202,
                                &json!({
                                    "success": true,
                                    "operation_id": operation.operation_id,
                                    "operation": operation,
                                    "full_resource_release": true,
                                }),
                            )
                            .await
                        }
                        Err(err) => {
                            send_json(
                                &exchange,
                                409,
                                &json!({"success": false, "error": err.to_string()}),
                            )
                            .await
                        }
                    }
                })
            });
            Ok(Implementation::Http(HttpImplementation::new(
                handler,
                ExecutionContract::NATIVE,
            )))
        }),
    )?;

    registry.register_with_context(
        "core.resources.operations",
        Arc::new(|_, context| {
            let discovery = context.discovery;
            let handler: Handler = Arc::new(move |request, exchange| {
                let discovery = discovery.clone();
                Box::pin(async move {
                    let Some(discovery) = discovery else {
                        return send_json(
                            &exchange,
                            503,
                            &json!({"success": false, "error": "resource operations require native discovery"}),
                        )
                        .await;
                    };
                    if request.method.eq_ignore_ascii_case("POST") {
                        let payload: Value = match serde_json::from_slice(&request.body) {
                            Ok(val) => val,
                            Err(err) => {
                                return send_json(
                                    &exchange,
                                    400,
                                    &json!({"success": false, "error": format!("invalid JSON: {err}")}),
                                )
                                .await;
                            }
                        };
                        let action = payload
                            .get("action")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim();
                        if !matches!(action, "force_teardown" | "abort") {
                            return send_json(
                                &exchange,
                                400,
                                &json!({"success": false, "error": "action must be 'force_teardown' or 'abort'"}),
                            )
                            .await;
                        }
                        let requested_version = payload
                            .get("service_version")
                            .and_then(Value::as_u64);
                        let target_version =
                            resolve_target_version_for_operations(&discovery, requested_version).await;
                        let scopes = match discovery
                            .list_resource_scopes_for_version_async(target_version)
                            .await
                        {
                            Ok(scopes) => scopes,
                            Err(err) => {
                                return send_json(
                                    &exchange,
                                    503,
                                    &json!({"success": false, "error": err.to_string()}),
                                )
                                .await;
                            }
                        };
                        let requested_scope: Option<ResourceScope> = payload
                            .get("scope")
                            .and_then(|v| serde_json::from_value(v.clone()).ok());
                        let requested_op_id = payload
                            .get("operation_id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty());
                        let reason = payload.get("reason").and_then(Value::as_str);
                        let mut target_scope: Option<(ResourceScope, String)> = None;
                        for scope in scopes {
                            if let Some(ref wanted) = requested_scope {
                                if &scope != wanted {
                                    continue;
                                }
                            }
                            if let Ok(ops) =
                                discovery.resource_operations_for_version(target_version, scope.clone())
                            {
                                if let Ok(Some(active)) = ops.active().await {
                                    if requested_op_id.is_none_or(|id| id == active.operation_id) {
                                        target_scope = Some((scope, active.operation_id));
                                        break;
                                    }
                                }
                            }
                        }
                        let Some((scope, op_id)) = target_scope else {
                            return send_json(
                                &exchange,
                                404,
                                &json!({"success": false, "error": "no matching active resource operation"}),
                            )
                            .await;
                        };
                        let ops = match discovery.resource_operations_for_version(target_version, scope) {
                            Ok(ops) => ops,
                            Err(err) => {
                                return send_json(
                                    &exchange,
                                    503,
                                    &json!({"success": false, "error": err.to_string()}),
                                )
                                .await;
                            }
                        };
                        return match ops.set_operation_control(&op_id, action, reason).await {
                            Ok(control) => {
                                send_json(
                                    &exchange,
                                    200,
                                    &json!({"success": true, "operation_id": op_id, "control": control}),
                                )
                                .await
                            }
                            Err(err) => {
                                send_json(
                                    &exchange,
                                    409,
                                    &json!({"success": false, "error": err.to_string()}),
                                )
                                .await
                            }
                        };
                    }
                    let target_version =
                        resolve_target_version_for_operations(&discovery, None).await;
                    let scopes = match discovery
                        .list_resource_scopes_for_version_async(target_version)
                        .await
                    {
                        Ok(scopes) => scopes,
                        Err(err) => {
                            return send_json(
                                &exchange,
                                503,
                                &json!({"success": false, "error": err.to_string()}),
                            )
                            .await;
                        }
                    };
                    let (groups, scope_errors) =
                        collect_scope_summaries_for_version(&discovery, target_version, scopes)
                            .await;
                    let mut response = json!({"success": true, "resource_groups": groups});
                    if let Some(ver) = target_version {
                        response["service_version"] = json!(ver);
                    }
                    if !scope_errors.is_empty() {
                        response["scope_errors"] = json!(scope_errors);
                    }
                    send_json(&exchange, 200, &response).await
                })
            });
            Ok(Implementation::Http(HttpImplementation::new(
                handler,
                ExecutionContract::NATIVE,
            )))
        }),
    )?;

    registry.register_with_context(
        "core.resources.scheduling",
        Arc::new(|_, context| {
            let discovery = context.discovery;
            let handler: Handler = Arc::new(move |request, exchange| {
                let discovery = discovery.clone();
                Box::pin(async move {
                    let Some(discovery) = discovery else {
                        return send_json(
                            &exchange,
                            503,
                            &json!({"success": false, "error": "scheduling config requires native discovery"}),
                        )
                        .await;
                    };
                    if request.method.eq_ignore_ascii_case("GET") {
                        let current = match discovery.refresh_scheduling_config_async().await {
                            Ok(cfg) => cfg,
                            Err(_) => discovery.scheduling_config(),
                        };
                        return send_json(
                            &exchange,
                            200,
                            &json!({"success": true, "scheduling": current}),
                        )
                        .await;
                    }
                    let raw_patch: Value = match request.json {
                        Some(Ok(value)) => value,
                        Some(Err(err)) => {
                            return send_json(
                                &exchange,
                                400,
                                &json!({"success": false, "error": err}),
                            )
                            .await;
                        }
                        None => match serde_json::from_slice(&request.body) {
                            Ok(value) => value,
                            Err(err) => {
                                return send_json(
                                    &exchange,
                                    400,
                                    &json!({"success": false, "error": err.to_string()}),
                                )
                                .await;
                            }
                        },
                    };
                    let patch_obj = raw_patch
                        .get("scheduling")
                        .filter(|v| v.is_object())
                        .unwrap_or(&raw_patch);
                    if !patch_obj.is_object() {
                        return send_json(
                            &exchange,
                            400,
                            &json!({"success": false, "error": "scheduling payload must be a JSON object"}),
                        )
                        .await;
                    }
                    let base_cfg = match discovery.refresh_scheduling_config_async().await {
                        Ok(cfg) => cfg,
                        Err(_) => discovery.scheduling_config(),
                    };
                    let mut merged = serde_json::to_value(base_cfg)
                        .unwrap_or_else(|_| json!({}));
                    merge_scheduling_patch(&mut merged, patch_obj);
                    let next: super::load::SchedulingConfig = match serde_json::from_value(merged) {
                        Ok(cfg) => cfg,
                        Err(err) => {
                            return send_json(
                                &exchange,
                                400,
                                &json!({"success": false, "error": err.to_string()}),
                            )
                            .await;
                        }
                    };
                    match discovery.update_scheduling_config_async(next).await {
                        Ok(updated) => {
                            send_json(
                                &exchange,
                                200,
                                &json!({"success": true, "scheduling": updated}),
                            )
                            .await
                        }
                        Err(err) => {
                            send_json(
                                &exchange,
                                400,
                                &json!({"success": false, "error": err.to_string()}),
                            )
                            .await
                        }
                    }
                })
            });
            Ok(Implementation::Http(HttpImplementation::new(
                handler,
                ExecutionContract::NATIVE,
            )))
        }),
    )?;

    registry.register_with_context(
        "core.resources.cluster_policy",
        Arc::new(|_, context| {
            let discovery = context.discovery;
            let handler: Handler = Arc::new(move |request, exchange| {
                let discovery = discovery.clone();
                Box::pin(async move {
                    let Some(discovery) = discovery else {
                        return send_json(
                            &exchange,
                            503,
                            &json!({"success": false, "error": "cluster policy requires native discovery"}),
                        )
                        .await;
                    };
                    let ns = discovery.resolve_cluster_namespace_async().await;
                    let sched = match discovery.cluster_scheduler(ns.clone()) {
                        Ok(s) => s,
                        Err(err) => {
                            return send_json(
                                &exchange,
                                500,
                                &json!({"success": false, "error": err.to_string()}),
                            )
                            .await;
                        }
                    };
                    let now_ts = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    if request.method.eq_ignore_ascii_case("GET") {
                        let policy = match sched.get_allocation_policy().await {
                            Ok(p) => p,
                            Err(err) => {
                                return send_json(
                                    &exchange,
                                    503,
                                    &json!({"success": false, "error": err.to_string()}),
                                )
                                .await;
                            }
                        };
                        let pool = sched.cluster_pool_snapshot(now_ts).await.ok();
                        return send_json(
                            &exchange,
                            200,
                            &json!({"success": true, "namespace": ns, "policy": policy, "cluster_pool": pool}),
                        )
                        .await;
                    }
                    let raw_patch: Value = match request.json {
                        Some(Ok(value)) => value,
                        Some(Err(err)) => {
                            return send_json(
                                &exchange,
                                400,
                                &json!({"success": false, "error": err}),
                            )
                            .await;
                        }
                        None => match serde_json::from_slice(&request.body) {
                            Ok(value) => value,
                            Err(err) => {
                                return send_json(
                                    &exchange,
                                    400,
                                    &json!({"success": false, "error": err.to_string()}),
                                )
                                .await;
                            }
                        },
                    };
                    let patch_obj = raw_patch
                        .get("policy")
                        .filter(|v| v.is_object())
                        .unwrap_or(&raw_patch);
                    if !patch_obj.is_object() {
                        return send_json(
                            &exchange,
                            400,
                            &json!({"success": false, "error": "cluster policy payload must be a JSON object"}),
                        )
                        .await;
                    }
                    let existing = match sched.get_allocation_policy().await {
                        Ok(value) => value,
                        Err(err) => {
                            return send_json(
                                &exchange,
                                503,
                                &json!({"success": false, "error": format!("failed reading current allocation policy: {err}")}),
                            )
                            .await;
                        }
                    };
                    let mut next = existing.unwrap_or_default();
                    if let Some(mode_val) = patch_obj.get("mode") {
                        match serde_json::from_value::<super::cluster_scheduler::AllocationMode>(mode_val.clone()) {
                            Ok(m) => next.mode = m,
                            Err(err) => {
                                return send_json(
                                    &exchange,
                                    400,
                                    &json!({"success": false, "error": format!("invalid mode: {err}")}),
                                )
                                .await;
                            }
                        }
                    }
                    if let Some(raw_grace) = patch_obj.get("node_evict_grace_seconds") {
                        let Some(grace) = raw_grace.as_u64() else {
                            return send_json(
                                &exchange,
                                400,
                                &json!({"success": false, "error": "invalid node_evict_grace_seconds"}),
                            )
                            .await;
                        };
                        next.node_evict_grace_seconds = grace;
                    }
                    if let Some(raw_cooldown) = patch_obj.get("reconcile_cooldown_seconds") {
                        let Some(cooldown) = raw_cooldown.as_u64() else {
                            return send_json(
                                &exchange,
                                400,
                                &json!({"success": false, "error": "invalid reconcile_cooldown_seconds"}),
                            )
                            .await;
                        };
                        next.reconcile_cooldown_seconds = cooldown;
                    }
                    if let Some(groups_val) = patch_obj.get("groups") {
                        if let Some(arr) = groups_val.as_array() {
                            let full_replace =
                                !arr.is_empty() && arr.iter().all(|g| g.get("nodes_needed").is_some());
                            if full_replace {
                                match serde_json::from_value::<Vec<super::cluster_scheduler::ResourceGroupSpec>>(
                                    groups_val.clone(),
                                ) {
                                    Ok(specs) => next.groups = specs,
                                    Err(err) => {
                                        return send_json(
                                            &exchange,
                                            400,
                                            &json!({"success": false, "error": err.to_string()}),
                                        )
                                        .await;
                                    }
                                }
                            } else {
                                for item in arr {
                                    let Some(gname) = item.get("group_name").and_then(Value::as_str) else {
                                        return send_json(
                                            &exchange,
                                            400,
                                            &json!({"success": false, "error": "group patch item requires string group_name"}),
                                        )
                                        .await;
                                    };
                                    let Some(spec) = next.groups.iter_mut().find(|g| g.group_name == gname) else {
                                        return send_json(
                                            &exchange,
                                            400,
                                            &json!({"success": false, "error": format!("unknown resource group '{gname}'")}),
                                        )
                                        .await;
                                    };
                                    if let Some(raw_min) = item.get("min_group_count") {
                                        let Some(v) = raw_min.as_u64() else {
                                            return send_json(
                                                &exchange,
                                                400,
                                                &json!({"success": false, "error": format!("invalid min_group_count for group '{gname}'")}),
                                            )
                                            .await;
                                        };
                                        spec.min_group_count = v as usize;
                                    }
                                    if let Some(max_field) = item.get("max_group_count") {
                                        if max_field.is_null() {
                                            spec.max_group_count = None;
                                        } else if let Some(v) = max_field.as_u64() {
                                            spec.max_group_count = Some(v as usize);
                                        } else {
                                            return send_json(
                                                &exchange,
                                                400,
                                                &json!({"success": false, "error": format!("invalid max_group_count for group '{gname}'")}),
                                            )
                                            .await;
                                        }
                                    }
                                    if let Some(raw_ratio) = item.get("target_ratio") {
                                        let Some(v) = raw_ratio.as_f64() else {
                                            return send_json(
                                                &exchange,
                                                400,
                                                &json!({"success": false, "error": format!("invalid target_ratio for group '{gname}'")}),
                                            )
                                            .await;
                                        };
                                        spec.target_ratio = v;
                                    }
                                    if let Some(raw_prio) = item.get("priority") {
                                        let Some(v) = raw_prio.as_i64().and_then(|n| i32::try_from(n).ok()) else {
                                            return send_json(
                                                &exchange,
                                                400,
                                                &json!({"success": false, "error": format!("invalid priority for group '{gname}'")}),
                                            )
                                            .await;
                                        };
                                        spec.priority = v;
                                    }
                                }
                            }
                        } else {
                            return send_json(
                                &exchange,
                                400,
                                &json!({"success": false, "error": "groups must be an array"}),
                            )
                            .await;
                        }
                    }
                    match sched.set_allocation_policy(&next).await {
                        Ok(()) => {
                            let pool = sched.cluster_pool_snapshot(now_ts).await.ok();
                            send_json(
                                &exchange,
                                200,
                                &json!({"success": true, "namespace": ns, "policy": next, "cluster_pool": pool}),
                            )
                            .await
                        }
                        Err(err) => {
                            send_json(
                                &exchange,
                                400,
                                &json!({"success": false, "error": err.to_string()}),
                            )
                            .await
                        }
                    }
                })
            });
            Ok(Implementation::Http(HttpImplementation::new(
                handler,
                ExecutionContract::NATIVE,
            )))
        }),
    )?;

    registry.register_with_context(
        "core.versions.status",
        Arc::new(|_, context| {
            let discovery = context.discovery;
            let handler: Handler = Arc::new(move |_request, exchange| {
                let discovery = discovery.clone();
                Box::pin(async move {
                    let Some(discovery) = discovery else {
                        return send_json(
                            &exchange,
                            503,
                            &json!({"success": false, "error": "version status requires native discovery"}),
                        )
                        .await;
                    };
                    let cluster_id = discovery.resolve_cluster_namespace_async().await;
                    let vreg = match discovery.version_registry(&cluster_id) {
                        Ok(vreg) => vreg,
                        Err(err) => {
                            return send_json(
                                &exchange,
                                503,
                                &json!({"success": false, "error": err.to_string()}),
                            )
                            .await;
                        }
                    };
                    let versions = match vreg.list_versions_async().await {
                        Ok(v) => v,
                        Err(err) => {
                            return send_json(
                                &exchange,
                                503,
                                &json!({"success": false, "error": err.to_string()}),
                            )
                            .await;
                        }
                    };
                    let latest_registered = vreg.latest_registered_async().await.ok().flatten();
                    let latest_ready = vreg.latest_ready_async().await.ok().flatten();
                    let active_fps = vreg.active_cache_fingerprints_async().await.unwrap_or_default();
                    let local_readiness = discovery.evaluate_version_readiness_async().await.ok().flatten();
                    send_json(
                        &exchange,
                        200,
                        &json!({
                            "success": true,
                            "cluster_id": cluster_id,
                            "local_service_version": discovery.service_version(),
                            "local_readiness": local_readiness,
                            "latest_registered": latest_registered,
                            "latest_ready": latest_ready,
                            "versions": versions,
                            "active_cache_fingerprints": active_fps,
                        }),
                    )
                    .await
                })
            });
            Ok(Implementation::Http(HttpImplementation::new(
                handler,
                ExecutionContract::NATIVE,
            )))
        }),
    )?;

    registry.register_with_context(
        "core.versions.transition",
        Arc::new(|_, context| {
            let discovery = context.discovery;
            let handler: Handler = Arc::new(move |request, exchange| {
                let discovery = discovery.clone();
                Box::pin(async move {
                    let Some(discovery) = discovery else {
                        return send_json(
                            &exchange,
                            503,
                            &json!({"success": false, "error": "version control requires native discovery"}),
                        )
                        .await;
                    };
                    let payload: Value = match request.json {
                        Some(Ok(v)) => v,
                        Some(Err(err)) => {
                            return send_json(&exchange, 400, &json!({"success": false, "error": err})).await;
                        }
                        None => match serde_json::from_slice(&request.body) {
                            Ok(v) => v,
                            Err(err) => {
                                return send_json(&exchange, 400, &json!({"success": false, "error": err.to_string()})).await;
                            }
                        },
                    };
                    let action = payload
                        .get("state")
                        .or_else(|| payload.get("action"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
                        .to_ascii_lowercase();
                    let cluster_id = discovery.resolve_cluster_namespace_async().await;
                    let vreg = match discovery.version_registry(&cluster_id) {
                        Ok(vreg) => vreg,
                        Err(err) => {
                            return send_json(&exchange, 503, &json!({"success": false, "error": err.to_string()})).await;
                        }
                    };
                    if action == "reap" {
                        let stale_after = payload
                            .get("stale_after_seconds")
                            .and_then(Value::as_u64)
                            .unwrap_or(super::version::DEFAULT_STALE_VERSION_RETIRE_SECS);
                        let purge_cache = payload
                            .get("purge_orphaned_cache")
                            .and_then(Value::as_bool)
                            .unwrap_or(true);
                        let allocated_versions: Vec<u64> = match discovery.cluster_scheduler(cluster_id.clone()) {
                            Ok(sched) => match sched.list_allocations().await {
                                Ok(allocs) => {
                                    let mut set = std::collections::BTreeSet::new();
                                    for alloc in allocs.values() {
                                        if let Some(v) = alloc.service_version {
                                            set.insert(v);
                                        }
                                    }
                                    set.into_iter().collect()
                                }
                                Err(_) => Vec::new(),
                            },
                            Err(_) => Vec::new(),
                        };
                        return match vreg
                            .reap_stale_versions_async(stale_after, 10.0, &allocated_versions, purge_cache)
                            .await
                        {
                            Ok(reports) => {
                                send_json(&exchange, 200, &json!({"success": true, "reaped": reports})).await
                            }
                            Err(err) => {
                                send_json(&exchange, 500, &json!({"success": false, "error": err.to_string()})).await
                            }
                        };
                    }
                    let Some(version) = payload.get("version").and_then(Value::as_u64) else {
                        return send_json(&exchange, 400, &json!({"success": false, "error": "version (u64) is required"})).await;
                    };
                    if action == "purge" || action == "gc" {
                        let purge_cache = payload
                            .get("purge_orphaned_cache")
                            .and_then(Value::as_bool)
                            .unwrap_or(true);
                        return match vreg.purge_retired_version_async(version, purge_cache).await {
                            Ok(report) => send_json(&exchange, 200, &json!({"success": true, "purge": report})).await,
                            Err(err) => send_json(&exchange, 409, &json!({"success": false, "error": err.to_string()})).await,
                        };
                    }
                    let target = match action.as_str() {
                        "ready" => VersionState::Ready,
                        "drain" | "draining" => VersionState::Draining,
                        "retire" | "retired" => VersionState::Retired,
                        _ => {
                            return send_json(
                                &exchange,
                                400,
                                &json!({"success": false, "error": "state/action must be ready, draining, retired, purge, or reap"}),
                            )
                            .await;
                        }
                    };
                    match vreg.transition_version_async(version, target).await {
                        Ok(record) => send_json(&exchange, 200, &json!({"success": true, "version": record})).await,
                        Err(err) => send_json(&exchange, 409, &json!({"success": false, "error": err.to_string()})).await,
                    }
                })
            });
            Ok(Implementation::Http(HttpImplementation::new(
                handler,
                ExecutionContract::NATIVE,
            )))
        }),
    )
}

fn merge_scheduling_patch(target: &mut Value, patch: &Value) {
    if let (Some(dst), Some(src)) = (target.as_object_mut(), patch.as_object()) {
        for (k, v) in src {
            if k == "branch_routing" || k == "rules" {
                dst.insert(k.clone(), v.clone());
                continue;
            }
            if k == "role_overrides" || k == "interface_overrides" {
                if v.is_null() {
                    dst.insert(k.clone(), json!({}));
                    continue;
                }
                if let Some(src_entries) = v.as_object() {
                    if src_entries.is_empty() {
                        dst.insert(k.clone(), json!({}));
                        continue;
                    }
                    if !dst.get(k).is_some_and(Value::is_object) {
                        dst.insert(k.clone(), json!({}));
                    }
                    let dst_entries = dst
                        .get_mut(k)
                        .and_then(Value::as_object_mut)
                        .expect("overrides object");
                    for (entry_key, entry_val) in src_entries {
                        if entry_val.is_null() {
                            dst_entries.remove(entry_key);
                        } else if entry_val.is_object()
                            && dst_entries.get(entry_key).is_some_and(Value::is_object)
                        {
                            merge_scheduling_patch(dst_entries.get_mut(entry_key).unwrap(), entry_val);
                        } else {
                            dst_entries.insert(entry_key.clone(), entry_val.clone());
                        }
                    }
                    continue;
                }
            }
            if v.is_object() && dst.get(k).is_some_and(Value::is_object) {
                merge_scheduling_patch(dst.get_mut(k).unwrap(), v);
            } else {
                dst.insert(k.clone(), v.clone());
            }
        }
        // Keep mirrored secondary_dispatch <-> cache_affinity thresholds in sync
        // when a caller patches only secondary_dispatch.
        if let Some(sec) = src.get("secondary_dispatch").and_then(Value::as_object) {
            let patched_cache = src.get("cache_affinity").and_then(Value::as_object);
            if let Some(dst_cache) = dst.get_mut("cache_affinity").and_then(Value::as_object_mut) {
                if patched_cache.is_none_or(|c| !c.contains_key("short_max_uncached_tokens")) {
                    if let Some(v) = sec.get("max_primary_uncached_tokens") {
                        dst_cache.insert("short_max_uncached_tokens".into(), v.clone());
                    }
                }
                if patched_cache.is_none_or(|c| !c.contains_key("warm_hit_ratio_threshold")) {
                    if let Some(v) = sec.get("min_primary_hit_ratio") {
                        dst_cache.insert("warm_hit_ratio_threshold".into(), v.clone());
                    }
                }
            }
        }
        if let Some(cache) = src.get("cache_affinity").and_then(Value::as_object) {
            let patched_sec = src.get("secondary_dispatch").and_then(Value::as_object);
            if let Some(dst_sec) = dst.get_mut("secondary_dispatch").and_then(Value::as_object_mut) {
                if patched_sec.is_none_or(|s| !s.contains_key("max_primary_uncached_tokens")) {
                    if let Some(v) = cache.get("short_max_uncached_tokens") {
                        dst_sec.insert("max_primary_uncached_tokens".into(), v.clone());
                    }
                }
                if patched_sec.is_none_or(|s| !s.contains_key("min_primary_hit_ratio")) {
                    if let Some(v) = cache.get("warm_hit_ratio_threshold") {
                        dst_sec.insert("min_primary_hit_ratio".into(), v.clone());
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::resource_operations::PlacementTemplate;

    #[test]
    fn merge_scheduling_patch_replaces_rules_and_clears_null_role_overrides() {
        let mut base = json!({
            "branch_routing": {"default_branch": "long", "rules": [{"branch": "long"}]},
            "secondary_dispatch": {
                "enabled": true,
                "rules": {"default_branch": "long", "rules": [{"branch": "long"}]}
            },
            "role_overrides": {
                "llm_prefill": {"max_load_skew": 2},
                "llm": {"max_load_skew": 4}
            }
        });
        merge_scheduling_patch(
            &mut base,
            &json!({
                "branch_routing": null,
                "secondary_dispatch": {"rules": null},
                "role_overrides": {"llm_prefill": null}
            }),
        );
        assert!(base["branch_routing"].is_null());
        assert!(base["secondary_dispatch"]["rules"].is_null());
        assert!(base["role_overrides"].get("llm_prefill").is_none());
        assert_eq!(base["role_overrides"]["llm"]["max_load_skew"], 4);

        merge_scheduling_patch(&mut base, &json!({"role_overrides": {}}));
        assert!(base["role_overrides"].as_object().unwrap().is_empty());
    }

    #[test]
    fn merge_scheduling_patch_merges_and_clears_interface_overrides() {
        let mut base = json!({
            "interface_overrides": {
                "vision_encoder.interface.inspect_meta": {"max_load_skew": 2, "strategy": "weighted"},
                "vision_encoder.interface.encode": {"max_load_skew": 4}
            }
        });
        merge_scheduling_patch(
            &mut base,
            &json!({
                "interface_overrides": {
                    "vision_encoder.interface.inspect_meta": {"max_busy_ratio": 0.9},
                    "vision_encoder.interface.encode": null
                }
            }),
        );
        assert_eq!(
            base["interface_overrides"]["vision_encoder.interface.inspect_meta"]["strategy"],
            "weighted"
        );
        assert_eq!(
            base["interface_overrides"]["vision_encoder.interface.inspect_meta"]["max_busy_ratio"],
            0.9
        );
        assert!(base["interface_overrides"].get("vision_encoder.interface.encode").is_none());
    }

    #[test]
    fn resolves_zero_replica_group_roles_from_templates() {
        let mut inv = DeploymentInventory {
            version: 1,
            scope: ResourceScope {
                deployment_id: "dep".into(),
                resource_group: "rg".into(),
            },
            instances: BTreeMap::new(),
            templates: BTreeMap::new(),
        };
        inv.templates.insert(
            "llm_prefill_long".into(),
            PlacementTemplate::SingleNode {
                cpu_microcores: 0,
                accelerator_kind: Some("GPU".into()),
                accelerator_count: 1,
            },
        );
        assert_eq!(
            resolve_zero_replica_group_roles(&inv, "llm_prefill_long").unwrap(),
            vec!["llm_prefill_long".to_string()]
        );
        assert_eq!(
            resolve_zero_replica_group_roles(&inv, "long_group").unwrap(),
            vec!["llm_prefill_long".to_string()]
        );
        assert!(resolve_zero_replica_group_roles(&inv, "unknown_group").is_err());
    }

    #[test]
    fn plan_from_target_counts_supports_cross_tp_split_and_merge() {
        use crate::discovery::resource_operations::ManagedInstance;
        use crate::discovery::resource_plan::{InstanceVersion, ResourceVector};
        let scope = ResourceScope {
            deployment_id: "dep".into(),
            resource_group: "rg".into(),
        };
        let dev = |idx: usize| format!(r#"["node-a","accelerator","GPU",{idx}]"#);
        let mut split_instances = BTreeMap::new();
        split_instances.insert(
            "long-0".into(),
            ManagedInstance {
                scope: scope.clone(),
                identity: InstanceVersion {
                    instance_id: "long-0".into(),
                    boot_id: "b0".into(),
                },
                role: "llm_prefill_long".into(),
                resources: ResourceVector {
                    quantities: [(dev(0), 1), (dev(1), 1)].into(),
                },
                exclusive_resources: [dev(0), dev(1)].into(),
                execution: None,
            },
        );
        let mut templates = BTreeMap::new();
        templates.insert(
            "llm_prefill_long".into(),
            PlacementTemplate::SingleNode {
                cpu_microcores: 0,
                accelerator_kind: Some("GPU".into()),
                accelerator_count: 2,
            },
        );
        templates.insert(
            "llm_prefill".into(),
            PlacementTemplate::SingleNode {
                cpu_microcores: 0,
                accelerator_kind: Some("GPU".into()),
                accelerator_count: 1,
            },
        );
        let inv_split = DeploymentInventory {
            scope: scope.clone(),
            version: 1,
            instances: split_instances,
            templates: templates.clone(),
        };
        let split_targets = BTreeMap::from([
            ("llm_prefill_long".to_owned(), 0usize),
            ("llm_prefill".to_owned(), 2usize),
        ]);
        let split_plan = plan_from_target_counts(&inv_split, &split_targets, 30).unwrap();
        assert_eq!(split_plan.remove.len(), 1);
        assert_eq!(split_plan.add.len(), 2);
        assert!(split_plan.add.iter().all(|a| a.role == "llm_prefill"));
        let added_devs: BTreeSet<String> = split_plan
            .add
            .iter()
            .flat_map(|a| a.resources.quantities.keys().cloned())
            .collect();
        assert_eq!(added_devs, BTreeSet::from([dev(0), dev(1)]));

        let mut merge_instances = BTreeMap::new();
        for idx in 0..2 {
            merge_instances.insert(
                format!("short-{idx}"),
                ManagedInstance {
                    scope: scope.clone(),
                    identity: InstanceVersion {
                        instance_id: format!("short-{idx}"),
                        boot_id: format!("bs-{idx}"),
                    },
                    role: "llm_prefill".into(),
                    resources: ResourceVector {
                        quantities: [(dev(idx), 1)].into(),
                    },
                    exclusive_resources: [dev(idx)].into(),
                    execution: None,
                },
            );
        }
        let inv_merge = DeploymentInventory {
            scope,
            version: 2,
            instances: merge_instances,
            templates,
        };
        let merge_targets = BTreeMap::from([
            ("llm_prefill".to_owned(), 0usize),
            ("llm_prefill_long".to_owned(), 1usize),
        ]);
        let merge_plan = plan_from_target_counts(&inv_merge, &merge_targets, 30).unwrap();
        assert_eq!(merge_plan.remove.len(), 2);
        assert_eq!(merge_plan.add.len(), 1);
        assert_eq!(merge_plan.add[0].role, "llm_prefill_long");
        assert_eq!(merge_plan.add[0].resources.quantities.len(), 2);
    }

    #[test]
    fn merge_scheduling_patch_syncs_secondary_dispatch_and_cache_affinity_thresholds() {
        let mut base = json!({
            "secondary_dispatch": {
                "max_primary_uncached_tokens": 8192,
                "min_primary_hit_ratio": 0.70
            },
            "cache_affinity": {
                "short_max_uncached_tokens": 8192,
                "warm_hit_ratio_threshold": 0.70
            }
        });
        merge_scheduling_patch(
            &mut base,
            &json!({"secondary_dispatch": {"max_primary_uncached_tokens": 4096, "min_primary_hit_ratio": 0.65}}),
        );
        assert_eq!(base["cache_affinity"]["short_max_uncached_tokens"], 4096);
        assert_eq!(base["cache_affinity"]["warm_hit_ratio_threshold"], 0.65);

        merge_scheduling_patch(
            &mut base,
            &json!({"cache_affinity": {"short_max_uncached_tokens": 2048, "warm_hit_ratio_threshold": 0.55}}),
        );
        assert_eq!(base["secondary_dispatch"]["max_primary_uncached_tokens"], 2048);
        assert_eq!(base["secondary_dispatch"]["min_primary_hit_ratio"], 0.55);
    }

    #[test]
    fn plan_from_group_counts_parses_deployment_group_execution_ids() {
        use crate::discovery::resource_operations::{ExecutionGroup, ManagedInstance};
        use crate::discovery::resource_plan::{InstanceVersion, ResourceVector};
        let scope = ResourceScope {
            deployment_id: "dep".into(),
            resource_group: "rg".into(),
        };
        let mut instances = BTreeMap::new();
        // Two prefill_group replicas (each 2 GPUs: 1x llm_prefill + 1x llm_prefill_long)
        // and one decode_group replica (2 GPUs: 2x llm).
        for grp_idx in 0..2 {
            let node = format!("node-p{grp_idx}");
            let dev0 = format!(r#"["{node}","accelerator","GPU",0]"#);
            let dev1 = format!(r#"["{node}","accelerator","GPU",1]"#);
            instances.insert(
                format!("prefill-{grp_idx}"),
                ManagedInstance {
                    scope: scope.clone(),
                    identity: InstanceVersion { instance_id: format!("prefill-{grp_idx}"), boot_id: "b".into() },
                    role: "llm_prefill".into(),
                    resources: ResourceVector { quantities: [(dev0.clone(), 1)].into() },
                    exclusive_resources: [dev0].into(),
                    execution: Some(ExecutionGroup { id: format!("llm_prefill:replica:prefill_group_{grp_idx}_0"), members: 1 }),
                },
            );
            instances.insert(
                format!("long-{grp_idx}"),
                ManagedInstance {
                    scope: scope.clone(),
                    identity: InstanceVersion { instance_id: format!("long-{grp_idx}"), boot_id: "b".into() },
                    role: "llm_prefill_long".into(),
                    resources: ResourceVector { quantities: [(dev1.clone(), 1)].into() },
                    exclusive_resources: [dev1].into(),
                    execution: Some(ExecutionGroup { id: format!("llm_prefill_long:replica:prefill_group_{grp_idx}_0"), members: 1 }),
                },
            );
        }
        for rep_idx in 0..2 {
            let dev = format!(r#"["node-d0","accelerator","GPU",{rep_idx}]"#);
            instances.insert(
                format!("decode-0-{rep_idx}"),
                ManagedInstance {
                    scope: scope.clone(),
                    identity: InstanceVersion { instance_id: format!("decode-0-{rep_idx}"), boot_id: "b".into() },
                    role: "llm".into(),
                    resources: ResourceVector { quantities: [(dev.clone(), 1)].into() },
                    exclusive_resources: [dev].into(),
                    execution: Some(ExecutionGroup { id: format!("llm:replica:decode_group_0_{rep_idx}"), members: 1 }),
                },
            );
        }
        let mut templates = BTreeMap::new();
        for r in ["llm_prefill", "llm_prefill_long", "llm"] {
            templates.insert(
                r.into(),
                PlacementTemplate::SingleNode {
                    cpu_microcores: 0,
                    accelerator_kind: Some("GPU".into()),
                    accelerator_count: 1,
                },
            );
        }
        let inv = DeploymentInventory { scope, version: 1, instances, templates };
        let targets = BTreeMap::from([
            ("prefill_group".to_owned(), 1usize),
            ("decode_group".to_owned(), 2usize),
        ]);
        let plan = plan_from_group_counts(&inv, &targets, 30).unwrap();
        assert_eq!(plan.remove.len(), 2);
        assert_eq!(plan.add.len(), 2);
        assert!(plan.add.iter().all(|a| a.role == "llm"));
    }

    #[test]
    fn plan_from_target_counts_uses_ffd_and_best_fit_across_heterogeneous_nodes() {
        use crate::discovery::resource_operations::ManagedInstance;
        use crate::discovery::resource_plan::{InstanceVersion, ResourceVector};
        let scope = ResourceScope {
            deployment_id: "dep".into(),
            resource_group: "rg".into(),
        };
        let dev_a0 = r#"["node-a","accelerator","GPU",0]"#.to_owned();
        let dev_a1 = r#"["node-a","accelerator","GPU",1]"#.to_owned();
        let dev_b0 = r#"["node-b","accelerator","GPU",0]"#.to_owned();
        let mut instances = BTreeMap::new();
        instances.insert(
            "old-a0".into(),
            ManagedInstance {
                scope: scope.clone(),
                identity: InstanceVersion { instance_id: "old-a0".into(), boot_id: "b".into() },
                role: "old_role".into(),
                resources: ResourceVector { quantities: [(dev_a0.clone(), 1)].into() },
                exclusive_resources: [dev_a0].into(),
                execution: None,
            },
        );
        instances.insert(
            "old-a1".into(),
            ManagedInstance {
                scope: scope.clone(),
                identity: InstanceVersion { instance_id: "old-a1".into(), boot_id: "b".into() },
                role: "old_role".into(),
                resources: ResourceVector { quantities: [(dev_a1.clone(), 1)].into() },
                exclusive_resources: [dev_a1].into(),
                execution: None,
            },
        );
        instances.insert(
            "old-b0".into(),
            ManagedInstance {
                scope: scope.clone(),
                identity: InstanceVersion { instance_id: "old-b0".into(), boot_id: "b".into() },
                role: "old_role".into(),
                resources: ResourceVector { quantities: [(dev_b0.clone(), 1)].into() },
                exclusive_resources: [dev_b0].into(),
                execution: None,
            },
        );
        let mut templates = BTreeMap::new();
        templates.insert(
            "old_role".into(),
            PlacementTemplate::SingleNode { cpu_microcores: 0, accelerator_kind: Some("GPU".into()), accelerator_count: 1 },
        );
        // Alphabetically smaller role ("alpha_tp1") needs 1 GPU; larger role ("zeta_tp2") needs 2 GPUs.
        templates.insert(
            "alpha_tp1".into(),
            PlacementTemplate::SingleNode { cpu_microcores: 0, accelerator_kind: Some("GPU".into()), accelerator_count: 1 },
        );
        templates.insert(
            "zeta_tp2".into(),
            PlacementTemplate::SingleNode { cpu_microcores: 0, accelerator_kind: Some("GPU".into()), accelerator_count: 2 },
        );
        let inv = DeploymentInventory { scope, version: 1, instances, templates };
        let targets = BTreeMap::from([
            ("old_role".to_owned(), 0usize),
            ("alpha_tp1".to_owned(), 1usize),
            ("zeta_tp2".to_owned(), 1usize),
        ]);
        let plan = plan_from_target_counts(&inv, &targets, 30).unwrap();
        assert_eq!(plan.remove.len(), 3);
        assert_eq!(plan.add.len(), 2);
        let tp2 = plan.add.iter().find(|d| d.role == "zeta_tp2").unwrap();
        assert_eq!(tp2.resources.quantities.len(), 2);
        assert!(tp2.resources.quantities.keys().all(|k| k.contains("node-a")));
    }

    #[test]
    fn validate_group_count_bounds_protects_min_and_max_group_counts() {
        use super::super::cluster_scheduler::{
            AllocationMode, ClusterAllocationPolicy, ResourceGroupSpec,
        };
        use super::super::resource_operations::{ExecutionGroup, ManagedInstance};
        use super::super::resource_plan::{InstanceVersion, ResourceVector};

        let scope = ResourceScope {
            deployment_id: "dep-1".into(),
            resource_group: "cluster".into(),
        };
        let mk_member = |id: &str, grp: &str, idx: usize, role: &str| ManagedInstance {
            scope: scope.clone(),
            identity: InstanceVersion {
                instance_id: id.into(),
                boot_id: "boot-1".into(),
            },
            role: role.into(),
            resources: ResourceVector::default(),
            exclusive_resources: BTreeSet::new(),
            execution: Some(ExecutionGroup {
                id: format!("dep-1:replica:{grp}_{idx}_0"),
                members: 1,
            }),
        };
        let mut instances = BTreeMap::new();
        instances.insert("p0".into(), mk_member("p0", "prefill_group", 0, "llm_prefill"));
        instances.insert("p1".into(), mk_member("p1", "prefill_group", 1, "llm_prefill"));
        instances.insert("d0".into(), mk_member("d0", "decode_group", 0, "llm"));
        let inv = DeploymentInventory {
            scope,
            version: 1,
            instances,
            templates: BTreeMap::new(),
        };
        let policy = ClusterAllocationPolicy {
            mode: AllocationMode::RatioAuto,
            node_evict_grace_seconds: 30,
            reconcile_cooldown_seconds: 5,
            service_version: None,
            groups: vec![
                ResourceGroupSpec {
                    group_name: "prefill_group".into(),
                    nodes_needed: 1,
                    accelerators_per_node: 2,
                    cpu_microcores_per_node: 0,
                    accelerator_kind: "GPU".into(),
                    placement_strategy: None,
                    label_selector: BTreeMap::new(),
                    min_group_count: 1,
                    max_group_count: Some(3),
                    target_ratio: 1.0,
                    priority: 0,
                },
                ResourceGroupSpec {
                    group_name: "decode_group".into(),
                    nodes_needed: 1,
                    accelerators_per_node: 2,
                    cpu_microcores_per_node: 0,
                    accelerator_kind: "GPU".into(),
                    placement_strategy: None,
                    label_selector: BTreeMap::new(),
                    min_group_count: 2,
                    max_group_count: Some(3),
                    target_ratio: 1.0,
                    priority: 0,
                },
            ],
        };
        let shrink_below_min = BTreeMap::from([("prefill_group".into(), 0usize)]);
        assert!(validate_group_count_bounds(&inv, &shrink_below_min, &policy).is_err());

        let valid_scale = BTreeMap::from([
            ("prefill_group".into(), 1usize),
            ("decode_group".into(), 2usize),
        ]);
        assert!(validate_group_count_bounds(&inv, &valid_scale, &policy).is_ok());

        let exceed_max = BTreeMap::from([("prefill_group".into(), 4usize)]);
        assert!(validate_group_count_bounds(&inv, &exceed_max, &policy).is_err());

        // Already degraded decode_group (current=1 < min=2) may stay at 1 without shrinking further.
        let keep_degraded = BTreeMap::from([
            ("prefill_group".into(), 1usize),
            ("decode_group".into(), 1usize),
        ]);
        assert!(validate_group_count_bounds(&inv, &keep_degraded, &policy).is_ok());
    }
}
