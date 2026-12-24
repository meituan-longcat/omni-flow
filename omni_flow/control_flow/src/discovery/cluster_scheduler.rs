//! Decentralized Redis-backed cluster scheduler replacing Ray Head (GCS).
//!
//! Provides four shared primitives without any single-point master:
//! 1. **Node inventory**: each physical host's `NodeAgent` heartbeats its
//!    available accelerators, CPU microcores, and host IP into Redis with TTL.
//! 2. **Leader election with monotonic fencing epoch**: any node can contend
//!    for leadership via atomic Lua lease CAS; failover completes automatically
//!    when the leader's lease expires. Every command carries the leader's epoch
//!    so stale leaders cannot kill or launch processes after a network partition.
//! 3. **Atomic Gang + Layer-aware allocation (EP16/EP32 & single-GPU co-location)**:
//!    - `layer == 0` reserves exclusive physical accelerators across 1..N nodes
//!      in a single Redis Lua transaction (no partial allocation / deadlock).
//!    - `layer >= 1` co-locates onto the same physical devices already owned by
//!      an active `ExecutionGroup` without double-counting GPU capacity, while
//!      recording shared occupancy so the devices cannot be reclaimed until
//!      every co-located layer has exited.
//! 4. **Per-node command queue & process state**: leader dispatches start/stop
//!    commands to each target `node_id`; `NodeAgent` executes locally with
//!    `NativeProcessFence` and reports physical exit/readiness back to Redis.

use super::{redis_pool::RedisPool, DiscoveryError, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

fn invalid(message: impl Into<String>) -> DiscoveryError {
    DiscoveryError::Invalid(message.into())
}

fn encode<T: Serialize + ?Sized>(value: &T) -> Result<String> {
    serde_json::to_string(value).map_err(|e| invalid(e.to_string()))
}

fn decode<T: serde::de::DeserializeOwned>(raw: &str) -> Result<T> {
    serde_json::from_str(raw).map_err(|e| invalid(e.to_string()))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeDescriptor {
    pub node_id: String,
    pub host_ip: String,
    pub cpu_microcores: u64,
    pub accelerator_kind: String,
    pub accelerator_ids: Vec<u32>,
    #[serde(default)]
    pub labels: BTreeMap<String, String>,
    pub heartbeat_ts: u64,
}

impl NodeDescriptor {
    pub fn validate(&self) -> Result<()> {
        if self.node_id.is_empty() || self.host_ip.is_empty() {
            return Err(invalid("node_id and host_ip are required"));
        }
        let unique: BTreeSet<u32> = self.accelerator_ids.iter().copied().collect();
        if unique.len() != self.accelerator_ids.len() {
            return Err(invalid("duplicate accelerator_ids in node descriptor"));
        }
        if !self.accelerator_ids.is_empty() && self.accelerator_kind.is_empty() {
            return Err(invalid("accelerator_kind is required when accelerators are present"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LeaderLease {
    pub leader_id: String,
    pub epoch: u64,
}

/// One node slice inside a multi-node Gang allocation (e.g. 1 of 4 nodes in EP32).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleAllocation {
    pub bundle_index: u32,
    pub node_id: String,
    pub host_ip: String,
    pub cpu_microcores: u64,
    pub accelerator_kind: String,
    pub accelerator_ids: Vec<u32>,
}

/// Layer-aware reservation record stored atomically in Redis.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GangAllocation {
    pub allocation_id: String,
    pub group_name: String,
    pub epoch: u64,
    /// Owning monotonic service version (`None` for legacy/unversioned allocations).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_version: Option<u64>,
    pub bundles: Vec<BundleAllocation>,
    /// Co-located member IDs (layer 0 + layer >= 1) currently attached to this
    /// physical gang. Physical devices are freed only when this set is empty.
    #[serde(default)]
    pub attached_members: BTreeSet<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GangRequest {
    pub allocation_id: String,
    pub group_name: String,
    pub nodes_needed: usize,
    pub accelerators_per_node: usize,
    pub cpu_microcores_per_node: u64,
    pub accelerator_kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_version: Option<u64>,
    /// Optional preferred node IDs (e.g. during dynamic role conversion onto
    /// specific freed devices).
    #[serde(default)]
    pub preferred_nodes: Vec<String>,
    /// Optional placement strategy (`PACK`, `STRICT_PACK`, `SPREAD`, `STRICT_SPREAD`).
    /// Defaults to `STRICT_SPREAD` for backward compatibility with distinct-node gangs.
    #[serde(default)]
    pub placement_strategy: Option<String>,
}

impl GangRequest {
    pub fn validate(&self) -> Result<()> {
        if self.allocation_id.is_empty() || self.group_name.is_empty() || self.nodes_needed == 0 {
            return Err(invalid("invalid gang request identity or node count"));
        }
        if self.accelerators_per_node > 0 && self.accelerator_kind.is_empty() {
            return Err(invalid("accelerator_kind is required when requesting accelerators"));
        }
        if let Some(strategy) = &self.placement_strategy {
            if !matches!(
                strategy.to_ascii_uppercase().as_str(),
                "PACK" | "STRICT_PACK" | "SPREAD" | "STRICT_SPREAD"
            ) {
                return Err(invalid(format!("invalid placement_strategy: {strategy}")));
            }
        }
        Ok(())
    }
}

/// Pure deterministic multi-node Gang planner (handles EP16/EP32, single-node,
/// multi-bundle packing on a single multi-GPU host, and CPU-only bundles).
/// Avoids fragmenting full idle nodes when smaller allocations can pack onto
/// partially used nodes, and honors `placement_strategy`:
/// - `STRICT_SPREAD` (default): every bundle lands on a distinct physical node.
/// - `SPREAD`: prefers distinct nodes first, then wraps onto nodes with extra
///   free capacity if fewer distinct nodes exist than requested bundles.
/// - `PACK`: packs as many bundles as fit onto the same best-fit node first,
///   spilling to additional nodes if needed.
/// - `STRICT_PACK`: all bundles must fit on a single physical node.
pub fn plan_gang_allocation(
    request: &GangRequest,
    nodes: &[NodeDescriptor],
    occupied_devices: &BTreeMap<String, BTreeSet<u32>>,
    occupied_cpu: &BTreeMap<String, u64>,
    epoch: u64,
) -> Result<GangAllocation> {
    request.validate()?;
    let preferred_set: BTreeSet<&str> = request.preferred_nodes.iter().map(String::as_str).collect();
    let strategy = request
        .placement_strategy
        .as_deref()
        .map(str::to_ascii_uppercase)
        .unwrap_or_else(|| "STRICT_SPREAD".to_string());

    let mut candidates: Vec<(&NodeDescriptor, Vec<u32>, u64)> = Vec::new();
    for node in nodes {
        if request.accelerators_per_node > 0 && node.accelerator_kind != request.accelerator_kind {
            continue;
        }
        let used_cpu = occupied_cpu.get(&node.node_id).copied().unwrap_or(0);
        let free_cpu = node.cpu_microcores.saturating_sub(used_cpu);
        if free_cpu < request.cpu_microcores_per_node {
            continue;
        }
        let used_devs = occupied_devices.get(&node.node_id);
        let free_devs: Vec<u32> = node
            .accelerator_ids
            .iter()
            .copied()
            .filter(|id| !used_devs.is_some_and(|set| set.contains(id)))
            .collect();
        if free_devs.len() < request.accelerators_per_node {
            continue;
        }
        candidates.push((node, free_devs, free_cpu));
    }

    // Prefer explicit preferred_nodes first, then best-fit (fewest remaining
    // free devices that still satisfy the request) to preserve whole nodes for
    // large EP16/EP32 gangs.
    candidates.sort_by(|a, b| {
        let pref_a = preferred_set.contains(a.0.node_id.as_str());
        let pref_b = preferred_set.contains(b.0.node_id.as_str());
        pref_b
            .cmp(&pref_a)
            .then_with(|| a.1.len().cmp(&b.1.len()))
            .then_with(|| a.0.node_id.cmp(&b.0.node_id))
    });

    let max_bundles_on_node = |free_devs: &[u32], free_cpu: u64| -> usize {
        let by_cpu = if request.cpu_microcores_per_node == 0 {
            request.nodes_needed
        } else {
            (free_cpu / request.cpu_microcores_per_node) as usize
        };
        let by_dev = if request.accelerators_per_node == 0 {
            request.nodes_needed
        } else {
            free_devs.len() / request.accelerators_per_node
        };
        by_cpu.min(by_dev)
    };

    let mut bundles: Vec<BundleAllocation> = Vec::with_capacity(request.nodes_needed);
    match strategy.as_str() {
        "STRICT_SPREAD" => {
            if candidates.len() < request.nodes_needed {
                return Err(invalid(format!(
                    "insufficient nodes for gang '{}': need {} nodes x {} {} (found {})",
                    request.allocation_id,
                    request.nodes_needed,
                    request.accelerators_per_node,
                    request.accelerator_kind,
                    candidates.len()
                )));
            }
            for (idx, (node, free_devs, _)) in candidates.into_iter().take(request.nodes_needed).enumerate() {
                bundles.push(BundleAllocation {
                    bundle_index: idx as u32,
                    node_id: node.node_id.clone(),
                    host_ip: node.host_ip.clone(),
                    cpu_microcores: request.cpu_microcores_per_node,
                    accelerator_kind: request.accelerator_kind.clone(),
                    accelerator_ids: free_devs.into_iter().take(request.accelerators_per_node).collect(),
                });
            }
        }
        "STRICT_PACK" => {
            let picked = candidates
                .into_iter()
                .find(|(_, free_devs, free_cpu)| max_bundles_on_node(free_devs, *free_cpu) >= request.nodes_needed);
            let Some((node, free_devs, _)) = picked else {
                return Err(invalid(format!(
                    "insufficient single-node capacity for STRICT_PACK gang '{}': need {} bundles x {} {}",
                    request.allocation_id,
                    request.nodes_needed,
                    request.accelerators_per_node,
                    request.accelerator_kind,
                )));
            };
            for idx in 0..request.nodes_needed {
                let start = idx * request.accelerators_per_node;
                let end = start + request.accelerators_per_node;
                bundles.push(BundleAllocation {
                    bundle_index: idx as u32,
                    node_id: node.node_id.clone(),
                    host_ip: node.host_ip.clone(),
                    cpu_microcores: request.cpu_microcores_per_node,
                    accelerator_kind: request.accelerator_kind.clone(),
                    accelerator_ids: free_devs[start..end].to_vec(),
                });
            }
        }
        "PACK" => {
            let mut next_idx = 0usize;
            for (node, free_devs, free_cpu) in candidates {
                let cap = max_bundles_on_node(&free_devs, free_cpu);
                let take = cap.min(request.nodes_needed.saturating_sub(next_idx));
                for slot in 0..take {
                    let start = slot * request.accelerators_per_node;
                    let end = start + request.accelerators_per_node;
                    bundles.push(BundleAllocation {
                        bundle_index: next_idx as u32,
                        node_id: node.node_id.clone(),
                        host_ip: node.host_ip.clone(),
                        cpu_microcores: request.cpu_microcores_per_node,
                        accelerator_kind: request.accelerator_kind.clone(),
                        accelerator_ids: free_devs[start..end].to_vec(),
                    });
                    next_idx += 1;
                }
                if next_idx >= request.nodes_needed {
                    break;
                }
            }
        }
        "SPREAD" => {
            let mut state: Vec<(&NodeDescriptor, Vec<u32>, u64, usize)> = candidates
                .into_iter()
                .map(|(node, free_devs, free_cpu)| (node, free_devs, free_cpu, 0usize))
                .collect();
            while bundles.len() < request.nodes_needed {
                let mut progressed = false;
                for (node, free_devs, free_cpu, used_slots) in &mut state {
                    if bundles.len() >= request.nodes_needed {
                        break;
                    }
                    let cap = max_bundles_on_node(free_devs, *free_cpu);
                    if *used_slots < cap {
                        let start = (*used_slots) * request.accelerators_per_node;
                        let end = start + request.accelerators_per_node;
                        bundles.push(BundleAllocation {
                            bundle_index: bundles.len() as u32,
                            node_id: node.node_id.clone(),
                            host_ip: node.host_ip.clone(),
                            cpu_microcores: request.cpu_microcores_per_node,
                            accelerator_kind: request.accelerator_kind.clone(),
                            accelerator_ids: free_devs[start..end].to_vec(),
                        });
                        *used_slots += 1;
                        progressed = true;
                    }
                }
                if !progressed {
                    break;
                }
            }
        }
        _ => unreachable!("validated placement_strategy"),
    }

    if bundles.len() < request.nodes_needed {
        return Err(invalid(format!(
            "insufficient nodes for gang '{}': need {} bundles x {} {} (found {})",
            request.allocation_id,
            request.nodes_needed,
            request.accelerators_per_node,
            request.accelerator_kind,
            bundles.len()
        )));
    }

    Ok(GangAllocation {
        allocation_id: request.allocation_id.clone(),
        group_name: request.group_name.clone(),
        epoch,
        service_version: request.service_version,
        bundles,
        attached_members: BTreeSet::new(),
    })
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum NodeCommand {
    StartProcess {
        command_id: String,
        epoch: u64,
        process_id: String,
        allocation_id: String,
        role: String,
        layer: u32,
        executable: String,
        args: Vec<String>,
        env: BTreeMap<String, String>,
        accelerator_ids: Vec<u32>,
    },
    StopProcess {
        command_id: String,
        epoch: u64,
        process_id: String,
        owner_token: String,
        timeout_seconds: u64,
    },
    /// Stop and physically fence every local Role + MM process bound to `allocation_id`.
    StopAllocation {
        command_id: String,
        epoch: u64,
        allocation_id: String,
        timeout_seconds: u64,
    },
    /// Gracefully drain in-flight requests on all local Roles of `allocation_id`
    /// (entering `draining` to cut off new routing immediately, waiting up to
    /// `timeout_seconds` for active requests to settle), then stop Role -> MM
    /// with physical process fencing.
    DrainAllocation {
        command_id: String,
        epoch: u64,
        allocation_id: String,
        timeout_seconds: u64,
    },
}

/// Authoritative per-process health snapshot reported by each host's `NodeAgent`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProcessStatusRecord {
    pub process_id: String,
    pub allocation_id: String,
    pub node_id: String,
    pub role: String,
    pub kind: String,
    #[serde(default)]
    pub layer: u32,
    #[serde(default)]
    pub owner_token: String,
    #[serde(default)]
    pub pid: Option<u32>,
    pub alive: bool,
    pub healthy: bool,
    #[serde(default)]
    pub exit_code: Option<i32>,
    #[serde(default)]
    pub health_detail: String,
    #[serde(default)]
    pub updated_ts: u64,
}

/// Notice stored in Redis when a host begins graceful departure (e.g. SIGTERM,
/// preStop hook, operator drain, or Leader-initiated scale-in).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeDrainNotice {
    pub node_id: String,
    #[serde(default)]
    pub reason: String,
    pub requested_ts: u64,
    pub deadline_ts: u64,
    #[serde(default)]
    pub force: bool,
}

/// A `GangAllocation` whose bundles reference at least one node absent from `live_nodes`
/// or marked draining in `draining_nodes`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DegradedAllocation {
    pub allocation_id: String,
    pub group_name: String,
    pub dead_nodes: Vec<String>,
    pub surviving_nodes: Vec<String>,
    #[serde(default)]
    pub draining_nodes: Vec<String>,
    #[serde(default)]
    pub is_draining: bool,
    #[serde(default)]
    pub drain_deadline_ts: Option<u64>,
    pub first_seen_degraded_ts: u64,
    pub degraded_for_seconds: u64,
    pub ready_for_eviction: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum AllocationMode {
    Manual,
    #[default]
    RatioAuto,
}

fn default_accel_kind() -> String {
    "GPU".to_string()
}

fn default_min_group_count() -> usize {
    1
}

fn default_evict_grace_seconds() -> u64 {
    30
}

fn default_reconcile_cooldown_seconds() -> u64 {
    5
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceGroupSpec {
    pub group_name: String,
    pub nodes_needed: usize,
    pub accelerators_per_node: usize,
    #[serde(default)]
    pub cpu_microcores_per_node: u64,
    #[serde(default = "default_accel_kind")]
    pub accelerator_kind: String,
    #[serde(default)]
    pub placement_strategy: Option<String>,
    #[serde(default)]
    pub label_selector: BTreeMap<String, String>,
    #[serde(default = "default_min_group_count")]
    pub min_group_count: usize,
    #[serde(default)]
    pub max_group_count: Option<usize>,
    #[serde(default)]
    pub target_ratio: f64,
    #[serde(default)]
    pub priority: i32,
}

impl ResourceGroupSpec {
    pub fn validate(&self) -> Result<()> {
        if self.group_name.is_empty() || self.nodes_needed == 0 {
            return Err(invalid("resource group spec requires non-empty group_name and nodes_needed >= 1"));
        }
        if self.accelerators_per_node > 0 && self.accelerator_kind.is_empty() {
            return Err(invalid("accelerator_kind is required when accelerators_per_node > 0"));
        }
        if !self.target_ratio.is_finite() || self.target_ratio < 0.0 {
            return Err(invalid(format!("invalid target_ratio for group '{}'", self.group_name)));
        }
        if let Some(max) = self.max_group_count {
            if max < self.min_group_count {
                return Err(invalid(format!(
                    "group '{}' max_group_count ({max}) < min_group_count ({})",
                    self.group_name, self.min_group_count
                )));
            }
        }
        if let Some(strategy) = &self.placement_strategy {
            if !matches!(
                strategy.to_ascii_uppercase().as_str(),
                "PACK" | "STRICT_PACK" | "SPREAD" | "STRICT_SPREAD"
            ) {
                return Err(invalid(format!("invalid placement_strategy: {strategy}")));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ClusterAllocationPolicy {
    pub mode: AllocationMode,
    #[serde(default = "default_evict_grace_seconds")]
    pub node_evict_grace_seconds: u64,
    #[serde(default = "default_reconcile_cooldown_seconds")]
    pub reconcile_cooldown_seconds: u64,
    /// Target service version for floor/ratio planning (`None` counts all versions).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_version: Option<u64>,
    pub groups: Vec<ResourceGroupSpec>,
}

impl Default for ClusterAllocationPolicy {
    fn default() -> Self {
        Self {
            mode: AllocationMode::RatioAuto,
            node_evict_grace_seconds: default_evict_grace_seconds(),
            reconcile_cooldown_seconds: default_reconcile_cooldown_seconds(),
            service_version: None,
            groups: Vec::new(),
        }
    }
}

impl ClusterAllocationPolicy {
    pub fn validate(&self) -> Result<()> {
        let mut seen = BTreeSet::new();
        for spec in &self.groups {
            spec.validate()?;
            if !seen.insert(spec.group_name.as_str()) {
                return Err(invalid(format!("duplicate group_name '{}' in allocation policy", spec.group_name)));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterAllocationPlan {
    pub planned: Vec<GangAllocation>,
    pub group_counts_before: BTreeMap<String, usize>,
    pub group_counts_after: BTreeMap<String, usize>,
    pub unmet_floors: BTreeMap<String, usize>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodePoolSummary {
    pub node_id: String,
    pub host_ip: String,
    pub accelerator_kind: String,
    pub accelerators_total: usize,
    pub accelerators_used: usize,
    pub accelerators_free: usize,
    pub cpu_microcores_total: u64,
    pub cpu_microcores_used: u64,
    pub cpu_microcores_free: u64,
    pub labels: BTreeMap<String, String>,
    pub heartbeat_ts: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GroupQuotaSummary {
    pub group_name: String,
    pub current: usize,
    pub degraded: usize,
    pub min_group_count: usize,
    pub max_group_count: Option<usize>,
    pub target_ratio: f64,
    pub priority: i32,
    pub nodes_needed: usize,
    pub accelerators_per_node: usize,
    pub accelerator_kind: String,
}

/// Live stateful load and cache-hotness summary for one `GangAllocation`, supplied
/// generically by Control Flow / Data Flow telemetry without model-specific coupling.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AllocationLoadState {
    pub running_requests: usize,
    pub queued_requests: usize,
    pub active_sessions: usize,
    /// Normalized `[0.0, 1.0]` cache/KV hotness score across this gang's replicas.
    pub cache_hotness: f64,
    /// Normalized `[0.0, 1.0]` fraction of hot cache/KV pages held exclusively by this gang.
    pub exclusive_cache_ratio: f64,
    /// Hard protection flag (e.g. active conversion or operator pin).
    pub protected: bool,
}

/// Generic scale-in planning request. Completely decoupled from any external
/// orchestrator (K8s or bare-metal).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ScaleInRequest {
    /// Number of `GangAllocation`s to select for eviction (0 = compute deletion costs only).
    pub evict_allocation_count: usize,
    /// Optional target live node count; when set, selects evictable gangs until
    /// enough whole physical nodes are freed to reach `target_node_count`.
    pub target_node_count: Option<usize>,
    /// Optional per-group explicit eviction counts (`group_name -> count`).
    pub evict_group_counts: BTreeMap<String, usize>,
    /// Physical nodes externally forced to depart (e.g. host maintenance/preemption).
    pub forced_evict_nodes: Vec<String>,
    /// Highest active service version whose replicas are preferred to be retained
    /// over older versions during scale-in and deletion-cost ranking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_version: Option<u64>,
    /// Service versions explicitly marked `Draining`: their `min_group_count`
    /// floor is relaxed to 0 and they receive priority eviction / lowest cost.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub draining_versions: BTreeSet<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScaleInCandidate {
    pub allocation_id: String,
    pub group_name: String,
    pub node_ids: Vec<String>,
    pub cost_score: f64,
    pub evictable: bool,
    pub blocked_reason: Option<String>,
    pub deletion_cost_hint: i32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClusterScaleInPlan {
    pub candidates: Vec<ScaleInCandidate>,
    pub selected_allocations: Vec<GangAllocation>,
    pub selected_node_ids: Vec<String>,
    /// Generic per-node eviction-cost hints (negative = evict first, higher positive = protect).
    /// Consumed by optional external orchestrator adapters (e.g. K8s `pod-deletion-cost`).
    pub node_deletion_costs: BTreeMap<String, i32>,
    pub group_counts_before: BTreeMap<String, usize>,
    pub group_counts_after: BTreeMap<String, usize>,
    pub floor_violations: BTreeMap<String, usize>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClusterPoolSnapshot {
    pub namespace: String,
    pub leader: Option<LeaderLease>,
    pub nodes_alive: usize,
    pub accelerators_total: usize,
    pub accelerators_used: usize,
    pub accelerators_free: usize,
    pub nodes: Vec<NodePoolSummary>,
    pub allocations_total: usize,
    pub degraded_allocations: Vec<DegradedAllocation>,
    pub allocation_policy: Option<ClusterAllocationPolicy>,
    pub group_quotas: Vec<GroupQuotaSummary>,
    #[serde(default)]
    pub draining_nodes: Vec<NodeDrainNotice>,
    #[serde(default)]
    pub node_deletion_costs: BTreeMap<String, i32>,
}

pub fn matches_label_selector(actual: Option<&str>, expected: &str) -> bool {
    if let Some(inner) = expected.strip_prefix("in(").and_then(|s| s.strip_suffix(')')) {
        let values: Vec<&str> = inner
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        return actual.is_some_and(|val| values.contains(&val));
    }
    if let Some(inner) = expected.strip_prefix("!in(").and_then(|s| s.strip_suffix(')')) {
        let values: Vec<&str> = inner
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        return actual.is_some_and(|val| !values.contains(&val));
    }
    if let Some(negated) = expected.strip_prefix('!') {
        return actual != Some(negated);
    }
    actual == Some(expected)
}

pub fn node_matches_labels(
    node_labels: &BTreeMap<String, String>,
    selector: &BTreeMap<String, String>,
) -> bool {
    selector
        .iter()
        .all(|(k, expected)| matches_label_selector(node_labels.get(k).map(String::as_str), expected))
}

/// Pure deterministic detector for `GangAllocation`s impacted by dead/expired nodes.
/// Returns the current degraded list together with the refreshed `degraded_since`
/// timestamp map (clearing entries whose nodes recovered before eviction).
pub fn detect_degraded_allocations(
    allocations: &BTreeMap<String, GangAllocation>,
    live_nodes: &[NodeDescriptor],
    prev_degraded_since: &BTreeMap<String, u64>,
    now_ts: u64,
    grace_seconds: u64,
) -> (Vec<DegradedAllocation>, BTreeMap<String, u64>) {
    detect_degraded_allocations_with_draining(
        allocations,
        live_nodes,
        &BTreeMap::new(),
        prev_degraded_since,
        now_ts,
        grace_seconds,
    )
}

/// Deterministic detector for `GangAllocation`s impacted by either dead/expired nodes
/// (honoring `grace_seconds`) OR actively draining nodes (immediate eviction with grace = 0s
/// so multi-node Gang peers drain synchronously before termination deadline).
pub fn detect_degraded_allocations_with_draining(
    allocations: &BTreeMap<String, GangAllocation>,
    live_nodes: &[NodeDescriptor],
    draining_nodes: &BTreeMap<String, NodeDrainNotice>,
    prev_degraded_since: &BTreeMap<String, u64>,
    now_ts: u64,
    grace_seconds: u64,
) -> (Vec<DegradedAllocation>, BTreeMap<String, u64>) {
    let live_set: BTreeSet<&str> = live_nodes.iter().map(|n| n.node_id.as_str()).collect();
    let mut degraded = Vec::new();
    let mut next_since = BTreeMap::new();
    for (alloc_id, alloc) in allocations {
        let mut dead_set = BTreeSet::new();
        let mut surviving_set = BTreeSet::new();
        let mut draining_set = BTreeSet::new();
        let mut earliest_deadline: Option<u64> = None;
        for bundle in &alloc.bundles {
            if let Some(notice) = draining_nodes.get(&bundle.node_id) {
                draining_set.insert(bundle.node_id.clone());
                earliest_deadline = Some(match earliest_deadline {
                    Some(cur) => cur.min(notice.deadline_ts),
                    None => notice.deadline_ts,
                });
            }
            if live_set.contains(bundle.node_id.as_str()) {
                surviving_set.insert(bundle.node_id.clone());
            } else {
                dead_set.insert(bundle.node_id.clone());
            }
        }
        let is_draining = !draining_set.is_empty();
        if !dead_set.is_empty() || is_draining {
            let first_seen = prev_degraded_since.get(alloc_id).copied().unwrap_or(now_ts);
            next_since.insert(alloc_id.clone(), first_seen);
            let elapsed = now_ts.saturating_sub(first_seen);
            degraded.push(DegradedAllocation {
                allocation_id: alloc_id.clone(),
                group_name: alloc.group_name.clone(),
                dead_nodes: dead_set.into_iter().collect(),
                surviving_nodes: surviving_set.into_iter().collect(),
                draining_nodes: draining_set.into_iter().collect(),
                is_draining,
                drain_deadline_ts: earliest_deadline,
                first_seen_degraded_ts: first_seen,
                degraded_for_seconds: elapsed,
                ready_for_eviction: is_draining || elapsed >= grace_seconds,
            });
        }
    }
    (degraded, next_since)
}

fn next_allocation_id(group_name: &str, used_ids: &mut BTreeSet<String>) -> String {
    let mut idx = 0usize;
    loop {
        let candidate = format!("pg_{group_name}_{idx}");
        if used_ids.insert(candidate.clone()) {
            return candidate;
        }
        idx += 1;
    }
}

fn record_allocation_occupancy(
    alloc: &GangAllocation,
    occupied_devices: &mut BTreeMap<String, BTreeSet<u32>>,
    occupied_cpu: &mut BTreeMap<String, u64>,
) {
    for bundle in &alloc.bundles {
        occupied_devices
            .entry(bundle.node_id.clone())
            .or_default()
            .extend(bundle.accelerator_ids.iter().copied());
        *occupied_cpu.entry(bundle.node_id.clone()).or_insert(0) += bundle.cpu_microcores;
    }
}

/// Pure deterministic two-phase allocator for raw-machine cluster pools:
/// 1. **Floor phase (`min_group_count`)**: satisfies declared minimum group counts
///    in `priority DESC, group_name ASC` order.
/// 2. **Ratio phase (`target_ratio > 0` when `mode == RatioAuto`)**: distributes
///    remaining free machines using D'Hondt proportional allocation (minimum
///    `(current + 1) / target_ratio`, tie-broken by `priority DESC, target_ratio DESC,
///    group_name ASC`) while respecting `max_group_count`, `label_selector`, and
///    `placement_strategy`.
pub fn plan_cluster_allocations(
    policy: &ClusterAllocationPolicy,
    nodes: &[NodeDescriptor],
    existing_allocations: &BTreeMap<String, GangAllocation>,
    epoch: u64,
) -> Result<ClusterAllocationPlan> {
    policy.validate()?;
    let mut occupied_devices: BTreeMap<String, BTreeSet<u32>> = BTreeMap::new();
    let mut occupied_cpu: BTreeMap<String, u64> = BTreeMap::new();
    let mut used_ids: BTreeSet<String> = BTreeSet::new();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();

    for spec in &policy.groups {
        counts.insert(spec.group_name.clone(), 0);
    }
    for (alloc_id, alloc) in existing_allocations {
        used_ids.insert(alloc_id.clone());
        // Physical device/CPU occupancy is ALWAYS cluster-wide across all versions
        // so coexisting versions never double-allocate the same accelerator.
        record_allocation_occupancy(alloc, &mut occupied_devices, &mut occupied_cpu);
        if policy.service_version.is_none() || alloc.service_version == policy.service_version {
            *counts.entry(alloc.group_name.clone()).or_insert(0) += 1;
        }
    }
    let group_counts_before = counts.clone();
    let mut planned: Vec<GangAllocation> = Vec::new();
    let mut unmet_floors: BTreeMap<String, usize> = BTreeMap::new();

    let try_place = |spec: &ResourceGroupSpec,
                     occ_dev: &mut BTreeMap<String, BTreeSet<u32>>,
                     occ_cpu: &mut BTreeMap<String, u64>,
                     ids: &mut BTreeSet<String>|
     -> Option<GangAllocation> {
        let matching_nodes: Vec<NodeDescriptor> = if spec.label_selector.is_empty() {
            nodes.to_vec()
        } else {
            nodes
                .iter()
                .filter(|n| node_matches_labels(&n.labels, &spec.label_selector))
                .cloned()
                .collect()
        };
        if matching_nodes.is_empty() {
            return None;
        }
        let alloc_id = next_allocation_id(&spec.group_name, ids);
        let req = GangRequest {
            allocation_id: alloc_id.clone(),
            group_name: spec.group_name.clone(),
            nodes_needed: spec.nodes_needed,
            accelerators_per_node: spec.accelerators_per_node,
            cpu_microcores_per_node: spec.cpu_microcores_per_node,
            accelerator_kind: spec.accelerator_kind.clone(),
            service_version: policy.service_version,
            preferred_nodes: Vec::new(),
            placement_strategy: spec.placement_strategy.clone(),
        };
        match plan_gang_allocation(&req, &matching_nodes, occ_dev, occ_cpu, epoch) {
            Ok(alloc) => {
                record_allocation_occupancy(&alloc, occ_dev, occ_cpu);
                Some(alloc)
            }
            Err(_) => {
                ids.remove(&alloc_id);
                None
            }
        }
    };

    // Phase 1: satisfy min_group_count floors in deterministic priority order.
    let mut floor_order: Vec<usize> = (0..policy.groups.len()).collect();
    floor_order.sort_by(|&a, &b| {
        let sa = &policy.groups[a];
        let sb = &policy.groups[b];
        policy.groups[b]
            .priority
            .cmp(&policy.groups[a].priority)
            .then_with(|| sb.label_selector.len().cmp(&sa.label_selector.len()))
            .then_with(|| (!sb.label_selector.is_empty()).cmp(&(!sa.label_selector.is_empty())))
            .then_with(|| policy.groups[a].group_name.cmp(&policy.groups[b].group_name))
    });
    for idx in floor_order {
        let spec = &policy.groups[idx];
        while counts.get(&spec.group_name).copied().unwrap_or(0) < spec.min_group_count {
            if let Some(alloc) = try_place(spec, &mut occupied_devices, &mut occupied_cpu, &mut used_ids) {
                *counts.entry(spec.group_name.clone()).or_insert(0) += 1;
                planned.push(alloc);
            } else {
                let deficit = spec
                    .min_group_count
                    .saturating_sub(counts.get(&spec.group_name).copied().unwrap_or(0));
                if deficit > 0 {
                    unmet_floors.insert(spec.group_name.clone(), deficit);
                }
                break;
            }
        }
    }

    // Phase 2: distribute remaining capacity proportionally by target_ratio (D'Hondt).
    // Never expand beyond floors while any resource group has an unmet min_group_count
    // floor, preventing single-node groups from starving multi-node gang recovery.
    if policy.mode == AllocationMode::RatioAuto && unmet_floors.is_empty() {
        let max_iterations = nodes.len().saturating_mul(64).max(64);
        for _ in 0..max_iterations {
            let mut eligible: Vec<usize> = policy
                .groups
                .iter()
                .enumerate()
                .filter(|(_, spec)| {
                    spec.target_ratio > 0.0
                        && spec
                            .max_group_count
                            .is_none_or(|max| counts.get(&spec.group_name).copied().unwrap_or(0) < max)
                })
                .map(|(i, _)| i)
                .collect();
            if eligible.is_empty() {
                break;
            }
            eligible.sort_by(|&a, &b| {
                let sa = &policy.groups[a];
                let sb = &policy.groups[b];
                let ca = counts.get(&sa.group_name).copied().unwrap_or(0) as f64;
                let cb = counts.get(&sb.group_name).copied().unwrap_or(0) as f64;
                let score_a = (ca + 1.0) / sa.target_ratio;
                let score_b = (cb + 1.0) / sb.target_ratio;
                score_a
                    .total_cmp(&score_b)
                    .then_with(|| sb.priority.cmp(&sa.priority))
                    .then_with(|| sb.target_ratio.total_cmp(&sa.target_ratio))
                    .then_with(|| sa.group_name.cmp(&sb.group_name))
            });
            let mut placed_any = false;
            for idx in eligible {
                let spec = &policy.groups[idx];
                if let Some(alloc) = try_place(spec, &mut occupied_devices, &mut occupied_cpu, &mut used_ids) {
                    *counts.entry(spec.group_name.clone()).or_insert(0) += 1;
                    planned.push(alloc);
                    placed_any = true;
                    break;
                }
            }
            if !placed_any {
                break;
            }
        }
    }

    Ok(ClusterAllocationPlan {
        planned,
        group_counts_before,
        group_counts_after: counts,
        unmet_floors,
    })
}

/// Wrapper around `plan_cluster_allocations` that excludes draining nodes from
/// receiving any new Gang placement.
pub fn plan_cluster_allocations_excluding_draining(
    policy: &ClusterAllocationPolicy,
    nodes: &[NodeDescriptor],
    existing_allocations: &BTreeMap<String, GangAllocation>,
    draining_nodes: &BTreeMap<String, NodeDrainNotice>,
    epoch: u64,
) -> Result<ClusterAllocationPlan> {
    let schedulable: Vec<NodeDescriptor> = nodes
        .iter()
        .filter(|node| !draining_nodes.contains_key(&node.node_id))
        .cloned()
        .collect();
    plan_cluster_allocations(policy, &schedulable, existing_allocations, epoch)
}

/// Pure deterministic stateful scale-in planner over whole `GangAllocation`s.
///
/// Enforces `min_group_count` floors and hard protection flags, scores evictable
/// gangs by ratio surplus, live request/session load, stateful cache/KV hotness,
/// and whole-node reclaimability, and produces both selected victims and generic
/// per-node `node_deletion_costs` hints.
pub fn plan_cluster_scale_in(
    policy: &ClusterAllocationPolicy,
    nodes: &[NodeDescriptor],
    existing_allocations: &BTreeMap<String, GangAllocation>,
    load_states: &BTreeMap<String, AllocationLoadState>,
    draining_nodes: &BTreeMap<String, NodeDrainNotice>,
    request: &ScaleInRequest,
) -> Result<ClusterScaleInPlan> {
    policy.validate()?;
    let specs_by_group: BTreeMap<&str, &ResourceGroupSpec> = policy
        .groups
        .iter()
        .map(|spec| (spec.group_name.as_str(), spec))
        .collect();
    let forced_set: BTreeSet<&str> = request
        .forced_evict_nodes
        .iter()
        .map(String::as_str)
        .collect();

    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut version_counts: BTreeMap<(Option<u64>, String), usize> = BTreeMap::new();
    for spec in &policy.groups {
        counts.insert(spec.group_name.clone(), 0);
    }
    let mut node_to_allocs: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (alloc_id, alloc) in existing_allocations {
        *counts.entry(alloc.group_name.clone()).or_insert(0) += 1;
        *version_counts
            .entry((alloc.service_version, alloc.group_name.clone()))
            .or_insert(0) += 1;
        for bundle in &alloc.bundles {
            node_to_allocs
                .entry(bundle.node_id.clone())
                .or_default()
                .insert(alloc_id.clone());
        }
    }
    let group_counts_before = counts.clone();
    let version_counts_before = version_counts.clone();

    let ratio_sum: f64 = policy
        .groups
        .iter()
        .filter(|s| s.target_ratio > 0.0)
        .map(|s| s.target_ratio)
        .sum();

    let score_alloc = |alloc_id: &str,
                       alloc: &GangAllocation,
                       cur_counts: &BTreeMap<String, usize>,
                       cur_ver_counts: &BTreeMap<(Option<u64>, String), usize>,
                       chosen_ids: &BTreeSet<String>|
     -> (bool, Option<String>, f64, Vec<String>) {
        let load = load_states.get(alloc_id).cloned().unwrap_or_default();
        let node_ids: Vec<String> = alloc
            .bundles
            .iter()
            .map(|b| b.node_id.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let touches_forced = node_ids.iter().any(|nid| forced_set.contains(nid.as_str()));
        let touches_draining = node_ids.iter().any(|nid| draining_nodes.contains_key(nid));
        let is_draining_version = alloc
            .service_version
            .is_some_and(|v| request.draining_versions.contains(&v));
        let is_older_version = request
            .active_version
            .is_some_and(|active| alloc.service_version.is_some_and(|v| v < active));
        let spec = specs_by_group.get(alloc.group_name.as_str()).copied();
        let min_floor = if is_draining_version {
            0
        } else {
            spec.map_or(0, |s| s.min_group_count)
        };
        let cur_group_count = cur_ver_counts
            .get(&(alloc.service_version, alloc.group_name.clone()))
            .copied()
            .unwrap_or_else(|| cur_counts.get(&alloc.group_name).copied().unwrap_or(0));

        let mut evictable = true;
        let mut blocked_reason = None;
        if !touches_forced {
            if load.protected {
                evictable = false;
                blocked_reason = Some("protected".into());
            } else if cur_group_count <= min_floor {
                evictable = false;
                blocked_reason = Some("min_group_count_floor".into());
            }
        }

        let mut score = 0.0f64;
        if touches_forced || touches_draining {
            score -= 5000.0;
        }
        if is_draining_version {
            score -= 3000.0;
        } else if is_older_version {
            score -= 1000.0;
        }
        // 1. Ratio surplus / deficit (in RatioAuto mode)
        if policy.mode == AllocationMode::RatioAuto && ratio_sum > 0.0 {
            if let Some(s) = spec.filter(|s| s.target_ratio > 0.0) {
                let total_ratio_groups: usize = policy
                    .groups
                    .iter()
                    .filter(|g| g.target_ratio > 0.0)
                    .map(|g| cur_counts.get(&g.group_name).copied().unwrap_or(0))
                    .sum();
                let avg_marginal = (total_ratio_groups as f64) / ratio_sum;
                let own_marginal = (cur_group_count as f64) / s.target_ratio;
                if own_marginal > avg_marginal {
                    score -= 30.0 * (own_marginal - avg_marginal);
                } else if own_marginal < avg_marginal {
                    score += 60.0 * (avg_marginal - own_marginal);
                }
            }
        }
        // 2. Live request & session load (highest operational protection weight)
        score += 100.0 * (load.running_requests.saturating_add(load.queued_requests) as f64);
        score += 25.0 * (load.active_sessions as f64);
        // 3. Stateful KV / Prefix cache hotness & exclusivity
        let hot = if load.cache_hotness.is_finite() {
            load.cache_hotness.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let excl = if load.exclusive_cache_ratio.is_finite() {
            load.exclusive_cache_ratio.clamp(0.0, 1.0)
        } else {
            0.0
        };
        score += 40.0 * hot + 60.0 * excl;
        // 4. Whole-node reclaimability bonus (avoid stranding partial hosts)
        let frees_whole_nodes = !node_ids.is_empty()
            && node_ids.iter().all(|nid| {
                node_to_allocs
                    .get(nid)
                    .is_none_or(|set| set.iter().all(|id| id == alloc_id || chosen_ids.contains(id)))
            });
        if frees_whole_nodes {
            score -= 15.0;
        }
        // 5. Priority tie-break (lower priority evicted earlier)
        score += 0.1 * (spec.map_or(0, |s| s.priority) as f64);
        (evictable, blocked_reason, score, node_ids)
    };

    let mut selected_ids: BTreeSet<String> = BTreeSet::new();
    let mut selected_allocations: Vec<GangAllocation> = Vec::new();
    let mut remaining_group_targets = request.evict_group_counts.clone();
    let mut remaining_generic_evicts = request.evict_allocation_count;

    // Step 1: Select any allocation touching externally forced_evict_nodes immediately.
    if !forced_set.is_empty() {
        let mut forced_ids: Vec<String> = existing_allocations
            .iter()
            .filter(|(_, alloc)| {
                alloc
                    .bundles
                    .iter()
                    .any(|b| forced_set.contains(b.node_id.as_str()))
            })
            .map(|(id, _)| id.clone())
            .collect();
        forced_ids.sort();
        for alloc_id in forced_ids {
            if let Some(alloc) = existing_allocations.get(&alloc_id) {
                selected_ids.insert(alloc_id.clone());
                selected_allocations.push(alloc.clone());
                if let Some(cnt) = counts.get_mut(&alloc.group_name) {
                    *cnt = cnt.saturating_sub(1);
                }
                if let Some(vcnt) = version_counts.get_mut(&(alloc.service_version, alloc.group_name.clone())) {
                    *vcnt = vcnt.saturating_sub(1);
                }
                if let Some(rem) = remaining_group_targets.get_mut(&alloc.group_name) {
                    *rem = rem.saturating_sub(1);
                }
                remaining_generic_evicts = remaining_generic_evicts.saturating_sub(1);
            }
        }
    }

    let freed_nodes_count = |chosen: &BTreeSet<String>| -> usize {
        nodes
            .iter()
            .filter(|node| {
                node_to_allocs
                    .get(&node.node_id)
                    .is_none_or(|set| set.iter().all(|id| chosen.contains(id)))
            })
            .count()
    };
    let target_nodes_to_free = request
        .target_node_count
        .map(|target| nodes.len().saturating_sub(target))
        .unwrap_or(0);

    // Step 2: Iteratively select lowest-cost evictable gangs until all requested
    // per-group counts, generic evict count, and target_node_count are satisfied.
    loop {
        let need_group_specific = remaining_group_targets.values().any(|&v| v > 0);
        let need_nodes = request.target_node_count.is_some()
            && freed_nodes_count(&selected_ids) < target_nodes_to_free;
        if !need_group_specific && remaining_generic_evicts == 0 && !need_nodes {
            break;
        }
        let mut best: Option<(String, f64, i32)> = None;
        for (alloc_id, alloc) in existing_allocations {
            if selected_ids.contains(alloc_id) {
                continue;
            }
            if need_group_specific
                && remaining_group_targets
                    .get(&alloc.group_name)
                    .copied()
                    .unwrap_or(0)
                    == 0
            {
                continue;
            }
            let (evictable, _, score, _) =
                score_alloc(alloc_id, alloc, &counts, &version_counts, &selected_ids);
            if !evictable {
                continue;
            }
            let priority = specs_by_group
                .get(alloc.group_name.as_str())
                .map_or(0, |s| s.priority);
            let better = match &best {
                None => true,
                Some((best_id, best_score, best_prio)) => {
                    score
                        .total_cmp(best_score)
                        .then_with(|| priority.cmp(best_prio))
                        .then_with(|| best_id.cmp(alloc_id))
                        .is_lt()
                }
            };
            if better {
                best = Some((alloc_id.clone(), score, priority));
            }
        }
        let Some((winner_id, _, _)) = best else {
            break;
        };
        let alloc = existing_allocations[&winner_id].clone();
        selected_ids.insert(winner_id);
        if let Some(cnt) = counts.get_mut(&alloc.group_name) {
            *cnt = cnt.saturating_sub(1);
        }
        if let Some(vcnt) = version_counts.get_mut(&(alloc.service_version, alloc.group_name.clone())) {
            *vcnt = vcnt.saturating_sub(1);
        }
        if let Some(rem) = remaining_group_targets.get_mut(&alloc.group_name) {
            *rem = rem.saturating_sub(1);
        }
        remaining_generic_evicts = remaining_generic_evicts.saturating_sub(1);
        selected_allocations.push(alloc);
    }

    // Step 3: Build ranked candidate table + generic per-node deletion cost hints.
    let selected_rank: BTreeMap<&str, usize> = selected_allocations
        .iter()
        .enumerate()
        .map(|(idx, a)| (a.allocation_id.as_str(), idx))
        .collect();
    let mut candidates = Vec::with_capacity(existing_allocations.len());
    let mut alloc_cost_by_id: BTreeMap<String, i32> = BTreeMap::new();
    for (alloc_id, alloc) in existing_allocations {
        let (evictable, blocked_reason, score, node_ids) =
            score_alloc(alloc_id, alloc, &group_counts_before, &version_counts_before, &selected_ids);
        let deletion_cost_hint = if let Some(&rank) = selected_rank.get(alloc_id.as_str()) {
            -1000i32.saturating_add(rank as i32)
        } else if !evictable {
            let extra = score.max(0.0).min(10_000.0).round() as i32;
            10_000i32.saturating_add(extra)
        } else if alloc
            .service_version
            .is_some_and(|v| request.draining_versions.contains(&v))
        {
            let normalized = score.clamp(-3_500.0, 5_000.0).round() as i32;
            (3_000i32.saturating_add(normalized) / 10).clamp(-499, 200)
        } else if request
            .active_version
            .is_some_and(|active| alloc.service_version.is_some_and(|v| v < active))
        {
            let normalized = score.clamp(-1_500.0, 5_000.0).round() as i32;
            (1_200i32.saturating_add(normalized) / 10).clamp(1, 350)
        } else {
            let normalized = score.clamp(-400.0, 5_000.0).round() as i32;
            500i32.saturating_add(normalized).max(1)
        };
        alloc_cost_by_id.insert(alloc_id.clone(), deletion_cost_hint);
        candidates.push(ScaleInCandidate {
            allocation_id: alloc_id.clone(),
            group_name: alloc.group_name.clone(),
            node_ids,
            cost_score: score,
            evictable,
            blocked_reason,
            deletion_cost_hint,
        });
    }
    candidates.sort_by(|a, b| {
        a.deletion_cost_hint
            .cmp(&b.deletion_cost_hint)
            .then_with(|| a.cost_score.total_cmp(&b.cost_score))
            .then_with(|| b.allocation_id.cmp(&a.allocation_id))
    });

    let mut node_deletion_costs: BTreeMap<String, i32> = BTreeMap::new();
    let mut selected_node_ids: Vec<String> = Vec::new();
    for node in nodes {
        let resident = node_to_allocs.get(&node.node_id);
        match resident {
            None => {
                node_deletion_costs.insert(node.node_id.clone(), -2000);
                if request.target_node_count.is_some()
                    && selected_node_ids.len() < target_nodes_to_free
                {
                    selected_node_ids.push(node.node_id.clone());
                }
            }
            Some(alloc_ids) if alloc_ids.is_empty() => {
                node_deletion_costs.insert(node.node_id.clone(), -2000);
            }
            Some(alloc_ids) => {
                // Protect shared nodes with the MAXIMUM cost of any resident allocation.
                let max_cost = alloc_ids
                    .iter()
                    .filter_map(|id| alloc_cost_by_id.get(id).copied())
                    .max()
                    .unwrap_or(0);
                node_deletion_costs.insert(node.node_id.clone(), max_cost);
                if alloc_ids.iter().all(|id| selected_ids.contains(id)) {
                    selected_node_ids.push(node.node_id.clone());
                }
            }
        }
    }
    selected_node_ids.sort();
    selected_node_ids.dedup();

    let mut floor_violations = BTreeMap::new();
    if let Some(active_ver) = request.active_version {
        for spec in &policy.groups {
            let after = version_counts
                .get(&(Some(active_ver), spec.group_name.clone()))
                .copied()
                .unwrap_or(0);
            if after < spec.min_group_count {
                floor_violations.insert(spec.group_name.clone(), spec.min_group_count - after);
            }
        }
    } else {
        for spec in &policy.groups {
            let after = counts.get(&spec.group_name).copied().unwrap_or(0);
            if after < spec.min_group_count {
                floor_violations.insert(spec.group_name.clone(), spec.min_group_count - after);
            }
        }
    }

    Ok(ClusterScaleInPlan {
        candidates,
        selected_allocations,
        selected_node_ids,
        node_deletion_costs,
        group_counts_before,
        group_counts_after: counts,
        floor_violations,
    })
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommandReceipt {
    pub command_id: String,
    pub epoch: u64,
    pub node_id: String,
    pub ok: bool,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub pid: Option<u32>,
}

#[derive(Clone)]
pub struct ClusterScheduler {
    pool: Arc<RedisPool>,
    namespace: String,
}

impl ClusterScheduler {
    pub fn connect(redis_connection: &str, namespace: impl Into<String>) -> Result<Self> {
        let namespace = namespace.into();
        if namespace.is_empty() || namespace.len() > 128 {
            return Err(invalid("invalid cluster scheduler namespace"));
        }
        Ok(Self {
            pool: RedisPool::new(
                redis_connection,
                crate::hyperparams::discovery::CLUSTER_SCHEDULER_POOL_SIZE,
            )?,
            namespace,
        })
    }

    pub(super) fn from_pool(pool: Arc<RedisPool>, namespace: impl Into<String>) -> Result<Self> {
        let namespace = namespace.into();
        if namespace.is_empty() || namespace.len() > 128 {
            return Err(invalid("invalid cluster scheduler namespace"));
        }
        Ok(Self { pool, namespace })
    }

    fn leader_key(&self) -> String {
        format!("omni:cluster:{}:leader", self.namespace)
    }
    fn epoch_key(&self) -> String {
        format!("omni:cluster:{}:epoch", self.namespace)
    }
    fn node_key(&self, node_id: &str) -> String {
        format!("omni:cluster:{}:node:{node_id}", self.namespace)
    }
    fn nodes_set_key(&self) -> String {
        format!("omni:cluster:{}:nodes", self.namespace)
    }
    fn allocations_key(&self) -> String {
        format!("omni:cluster:{}:allocations", self.namespace)
    }
    fn node_commands_key(&self, node_id: &str) -> String {
        format!("omni:cluster:{}:commands:{node_id}", self.namespace)
    }
    fn node_processes_key(&self, node_id: &str) -> String {
        format!("omni:cluster:{}:node_procs:{node_id}", self.namespace)
    }
    fn degraded_since_key(&self) -> String {
        format!("omni:cluster:{}:degraded_since", self.namespace)
    }
    fn allocation_policy_key(&self) -> String {
        format!("omni:cluster:{}:allocation_policy", self.namespace)
    }
    fn draining_nodes_key(&self) -> String {
        format!("omni:cluster:{}:draining_nodes", self.namespace)
    }
    fn deletion_costs_key(&self) -> String {
        format!("omni:cluster:{}:deletion_costs", self.namespace)
    }

    /// Acquire or renew leadership with a monotonic fencing epoch.
    /// Returns `Ok(Some(LeaderLease))` if `candidate_id` is now the active leader,
    /// or `Ok(None)` if another live leader holds the lease.
    pub async fn try_acquire_or_renew_leader(
        &self,
        candidate_id: &str,
        lease_ttl_ms: u64,
    ) -> Result<Option<LeaderLease>> {
        self.try_acquire_or_renew_leader_with_floor(candidate_id, lease_ttl_ms, 0)
            .await
    }

    /// Acquire or renew leadership while enforcing a minimum monotonic fencing
    /// epoch floor. Protects against Redis asynchronous replication rollback
    /// after Sentinel failover where the newly promoted primary has a lower
    /// `epoch` counter than already observed by surviving `NodeAgent`s.
    pub async fn try_acquire_or_renew_leader_with_floor(
        &self,
        candidate_id: &str,
        lease_ttl_ms: u64,
        min_epoch: u64,
    ) -> Result<Option<LeaderLease>> {
        if candidate_id.is_empty()
            || lease_ttl_ms < crate::hyperparams::discovery::CLUSTER_SCHEDULER_MIN_LEASE_TTL_MS
        {
            return Err(invalid("invalid leader candidate or lease TTL"));
        }
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| {
            redis::Script::new(
                r#"
local floor = tonumber(ARGV[3]) or 0
local cur = redis.call('GET', KEYS[1])
if cur then
  local parsed = cjson.decode(cur)
  if parsed.leader_id == ARGV[1] then
    if floor > (tonumber(parsed.epoch) or 0) then
      local stored = tonumber(redis.call('GET', KEYS[2]) or '0') or 0
      local bumped = math.max(stored + 1, floor + 1)
      redis.call('SET', KEYS[2], tostring(bumped))
      local updated = cjson.encode({leader_id = ARGV[1], epoch = bumped})
      redis.call('SET', KEYS[1], updated, 'PX', ARGV[2])
      return {'ok', updated}
    end
    redis.call('PEXPIRE', KEYS[1], ARGV[2])
    return {'ok', cur}
  end
  return {'held', cur}
end
local stored = tonumber(redis.call('GET', KEYS[2]) or '0') or 0
local epoch = math.max(stored + 1, floor + 1)
redis.call('SET', KEYS[2], tostring(epoch))
local lease = cjson.encode({leader_id = ARGV[1], epoch = epoch})
redis.call('SET', KEYS[1], lease, 'PX', ARGV[2])
return {'ok', lease}
"#,
            )
        });
        let reply: Vec<String> = self
            .pool
            .invoke_script(
                script,
                vec![self.leader_key(), self.epoch_key()],
                vec![
                    candidate_id.to_owned(),
                    lease_ttl_ms.to_string(),
                    min_epoch.to_string(),
                ],
            )
            .await?;
        match reply.as_slice() {
            [status, raw] if status == "ok" => Ok(Some(decode(raw)?)),
            _ => Ok(None),
        }
    }

    pub async fn current_leader(&self) -> Result<Option<LeaderLease>> {
        let raw: Option<String> = self
            .pool
            .query_command(redis::cmd("GET").arg(self.leader_key()).clone())
            .await?;
        raw.as_deref().map(decode).transpose()
    }

    pub async fn heartbeat_node(&self, node: &NodeDescriptor, ttl_seconds: u64) -> Result<()> {
        node.validate()?;
        let ttl = ttl_seconds.max(crate::hyperparams::discovery::CLUSTER_SCHEDULER_MIN_NODE_TTL_S);
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| {
            redis::Script::new(
                r#"
redis.call('SET', KEYS[1], ARGV[1], 'EX', ARGV[2])
redis.call('SADD', KEYS[2], ARGV[3])
return 1
"#,
            )
        });
        let _: i64 = self
            .pool
            .invoke_script(
                script,
                vec![self.node_key(&node.node_id), self.nodes_set_key()],
                vec![encode(node)?, ttl.to_string(), node.node_id.clone()],
            )
            .await?;
        Ok(())
    }

    pub async fn live_nodes(&self) -> Result<Vec<NodeDescriptor>> {
        let ids: Vec<String> = self
            .pool
            .query_command(redis::cmd("SMEMBERS").arg(self.nodes_set_key()).clone())
            .await?;
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut mget = redis::cmd("MGET");
        for id in &ids {
            mget.arg(self.node_key(id));
        }
        let raws: Vec<Option<String>> = self.pool.query_command(mget).await?;
        let mut result = Vec::with_capacity(ids.len());
        let mut stale_ids = Vec::new();
        for (id, raw) in ids.into_iter().zip(raws.into_iter()) {
            match raw {
                Some(raw) => {
                    if let Ok(desc) = decode::<NodeDescriptor>(&raw) {
                        result.push(desc);
                    }
                }
                None => stale_ids.push(id),
            }
        }
        if !stale_ids.is_empty() {
            let mut srem = redis::cmd("SREM");
            srem.arg(self.nodes_set_key());
            for id in stale_ids {
                srem.arg(id);
            }
            let _: std::result::Result<i64, _> = self.pool.query_command(srem).await;
        }
        result.sort_by(|a, b| a.node_id.cmp(&b.node_id));
        Ok(result)
    }

    pub async fn list_allocations(&self) -> Result<BTreeMap<String, GangAllocation>> {
        let raw: BTreeMap<String, String> = self
            .pool
            .query_command(redis::cmd("HGETALL").arg(self.allocations_key()).clone())
            .await?;
        let mut out = BTreeMap::new();
        for (k, v) in raw {
            out.insert(k, decode(&v)?);
        }
        Ok(out)
    }

    /// Atomically commit a planned GangAllocation if and only if:
    /// - `leader_id` still holds the active lease at `epoch`, and
    /// - none of the requested physical accelerators on any target node are
    ///   currently held by another allocation, and
    /// - each target node's registered `cpu_microcores` capacity can cover
    ///   existing allocations plus this allocation's CPU demand.
    pub async fn commit_gang_allocation(
        &self,
        leader_id: &str,
        allocation: &GangAllocation,
    ) -> Result<()> {
        let requested_keys: Vec<String> = allocation
            .bundles
            .iter()
            .flat_map(|b| {
                b.accelerator_ids
                    .iter()
                    .map(move |dev| format!("{}:{}:{}", b.node_id, b.accelerator_kind, dev))
            })
            .collect();
        let mut requested_cpu: BTreeMap<&str, u64> = BTreeMap::new();
        for b in &allocation.bundles {
            let entry = requested_cpu.entry(b.node_id.as_str()).or_insert(0);
            *entry = entry
                .checked_add(b.cpu_microcores)
                .ok_or_else(|| invalid("gang allocation cpu_microcores overflow"))?;
        }
        let mut seen_req = BTreeSet::new();
        for key in &requested_keys {
            if !seen_req.insert(key.as_str()) {
                return Err(invalid(format!("duplicate requested accelerator in gang allocation: {key}")));
            }
        }
        let node_ids: Vec<&str> = requested_cpu.keys().copied().collect();
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| {
            redis::Script::new(
                r#"
local cur = redis.call('GET', KEYS[1])
if not cur then return 'not_leader' end
local lease = cjson.decode(cur)
if lease.leader_id ~= ARGV[1] or tostring(lease.epoch) ~= ARGV[2] then return 'stale_epoch' end
if redis.call('HEXISTS', KEYS[2], ARGV[3]) == 1 then return 'exists' end
local all = redis.call('HVALS', KEYS[2])
local occupied = {}
local used_cpu = {}
for _, raw in ipairs(all) do
  local alloc = cjson.decode(raw)
  for _, bundle in ipairs(alloc.bundles) do
    used_cpu[bundle.node_id] = (used_cpu[bundle.node_id] or 0) + (bundle.cpu_microcores or 0)
    for _, dev in ipairs(bundle.accelerator_ids) do
      occupied[bundle.node_id .. ':' .. bundle.accelerator_kind .. ':' .. tostring(dev)] = true
    end
  end
end
local req = cjson.decode(ARGV[5])
for _, k in ipairs(req) do
  if occupied[k] then return 'device_busy:' .. k end
end
local req_cpu = cjson.decode(ARGV[6])
local advertised = {}
for i = 4, #KEYS do
  local nraw = redis.call('GET', KEYS[i])
  if not nraw then
    return 'node_dead:' .. KEYS[i]
  end
  local node = cjson.decode(nraw)
  if redis.call('HEXISTS', KEYS[3], node.node_id) == 1 then
    return 'node_draining:' .. node.node_id
  end
  for _, dev in ipairs(node.accelerator_ids or {}) do
    advertised[node.node_id .. ':' .. (node.accelerator_kind or '') .. ':' .. tostring(dev)] = true
  end
  local need = req_cpu[node.node_id] or 0
  if need > 0 then
    local already = used_cpu[node.node_id] or 0
    if already + need > (node.cpu_microcores or 0) then
      return 'cpu_exhausted:' .. node.node_id
    end
  end
end
for _, k in ipairs(req) do
  if not advertised[k] then return 'device_missing:' .. k end
end
redis.call('HSET', KEYS[2], ARGV[3], ARGV[4])
return 'ok'
"#,
            )
        });
        let mut keys = Vec::with_capacity(3 + node_ids.len());
        keys.push(self.leader_key());
        keys.push(self.allocations_key());
        keys.push(self.draining_nodes_key());
        for node_id in &node_ids {
            keys.push(self.node_key(node_id));
        }
        let status: String = self
            .pool
            .invoke_script(
                script,
                keys,
                vec![
                    leader_id.to_owned(),
                    allocation.epoch.to_string(),
                    allocation.allocation_id.clone(),
                    encode(allocation)?,
                    encode(&requested_keys)?,
                    encode(&requested_cpu)?,
                ],
            )
            .await?;
        if status != "ok" {
            return Err(invalid(format!("gang allocation rejected: {status}")));
        }
        Ok(())
    }

    /// Attach a co-located layer member (layer 0 or layer >= 1) on an
    /// existing GangAllocation.
    pub async fn attach_member(
        &self,
        leader_id: &str,
        epoch: u64,
        allocation_id: &str,
        member_id: &str,
    ) -> Result<()> {
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| {
            redis::Script::new(
                r#"
local cur = redis.call('GET', KEYS[1])
if not cur then return 'not_leader' end
local lease = cjson.decode(cur)
if lease.leader_id ~= ARGV[1] or tostring(lease.epoch) ~= ARGV[2] then return 'stale_epoch' end
local raw = redis.call('HGET', KEYS[2], ARGV[3])
if not raw then return 'missing' end
local alloc = cjson.decode(raw)
local members = alloc.attached_members or {}
if type(members) ~= 'table' then members = {} end
local found = false
for _, m in ipairs(members) do
  if m == ARGV[4] then found = true break end
end
if not found then table.insert(members, ARGV[4]) end
alloc.attached_members = members
redis.call('HSET', KEYS[2], ARGV[3], cjson.encode(alloc))
return 'ok'
"#,
            )
        });
        let status: String = self
            .pool
            .invoke_script(
                script,
                vec![self.leader_key(), self.allocations_key()],
                vec![
                    leader_id.to_owned(),
                    epoch.to_string(),
                    allocation_id.to_owned(),
                    member_id.to_owned(),
                ],
            )
            .await?;
        if status != "ok" {
            return Err(invalid(format!("attach_member rejected: {status}")));
        }
        Ok(())
    }

    /// Detach a co-located layer member from an existing GangAllocation.
    /// When `release_if_empty` is true and no members remain, atomically
    /// deletes the allocation. Returns the number of remaining attached members.
    pub async fn detach_member(
        &self,
        leader_id: &str,
        epoch: u64,
        allocation_id: &str,
        member_id: &str,
        release_if_empty: bool,
    ) -> Result<usize> {
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| {
            redis::Script::new(
                r#"
local cur = redis.call('GET', KEYS[1])
if not cur then return {'err', 'not_leader'} end
local lease = cjson.decode(cur)
if lease.leader_id ~= ARGV[1] or tostring(lease.epoch) ~= ARGV[2] then return {'err', 'stale_epoch'} end
local raw = redis.call('HGET', KEYS[2], ARGV[3])
if not raw then return {'err', 'missing'} end
local alloc = cjson.decode(raw)
local kept = {}
if type(alloc.attached_members) == 'table' then
  for _, m in ipairs(alloc.attached_members) do
    if m ~= ARGV[4] then table.insert(kept, m) end
  end
end
if #kept == 0 and ARGV[5] == '1' then
  redis.call('HDEL', KEYS[2], ARGV[3])
  return {'ok', '0'}
end
if #kept == 0 then
  -- Avoid Lua cjson encoding an empty table as JSON `{}` instead of `[]`.
  alloc.attached_members = nil
else
  alloc.attached_members = kept
end
redis.call('HSET', KEYS[2], ARGV[3], cjson.encode(alloc))
return {'ok', tostring(#kept)}
"#,
            )
        });
        let reply: Vec<String> = self
            .pool
            .invoke_script(
                script,
                vec![self.leader_key(), self.allocations_key()],
                vec![
                    leader_id.to_owned(),
                    epoch.to_string(),
                    allocation_id.to_owned(),
                    member_id.to_owned(),
                    if release_if_empty { "1" } else { "0" }.to_owned(),
                ],
            )
            .await?;
        match reply.as_slice() {
            [status, remaining] if status == "ok" => remaining
                .parse::<usize>()
                .map_err(|e| invalid(format!("invalid detach_member count: {e}"))),
            [_, reason] => Err(invalid(format!("detach_member rejected: {reason}"))),
            _ => Err(invalid("detach_member rejected: invalid reply")),
        }
    }

    pub async fn release_gang_allocation(
        &self,
        leader_id: &str,
        epoch: u64,
        allocation_id: &str,
    ) -> Result<()> {
        self.release_gang_allocation_checked(leader_id, epoch, allocation_id, true)
            .await
    }

    /// Release a GangAllocation. When `force` is false, rejects release if
    /// any co-located `attached_members` are still registered on the gang.
    pub async fn release_gang_allocation_checked(
        &self,
        leader_id: &str,
        epoch: u64,
        allocation_id: &str,
        force: bool,
    ) -> Result<()> {
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| {
            redis::Script::new(
                r#"
local cur = redis.call('GET', KEYS[1])
if not cur then return 'not_leader' end
local lease = cjson.decode(cur)
if lease.leader_id ~= ARGV[1] or tostring(lease.epoch) ~= ARGV[2] then return 'stale_epoch' end
if ARGV[4] ~= '1' then
  local raw = redis.call('HGET', KEYS[2], ARGV[3])
  if raw then
    local alloc = cjson.decode(raw)
    if type(alloc.attached_members) == 'table' and #alloc.attached_members > 0 then
      return 'members_attached:' .. tostring(#alloc.attached_members)
    end
  end
end
redis.call('HDEL', KEYS[2], ARGV[3])
return 'ok'
"#,
            )
        });
        let status: String = self
            .pool
            .invoke_script(
                script,
                vec![self.leader_key(), self.allocations_key()],
                vec![
                    leader_id.to_owned(),
                    epoch.to_string(),
                    allocation_id.to_owned(),
                    if force { "1" } else { "0" }.to_owned(),
                ],
            )
            .await?;
        if status != "ok" {
            return Err(invalid(format!("release_gang_allocation rejected: {status}")));
        }
        Ok(())
    }

    pub async fn dispatch_command(
        &self,
        leader_id: &str,
        epoch: u64,
        node_id: &str,
        command: &NodeCommand,
    ) -> Result<()> {
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| {
            redis::Script::new(
                r#"
local cur = redis.call('GET', KEYS[1])
if not cur then return 'not_leader' end
local lease = cjson.decode(cur)
if lease.leader_id ~= ARGV[1] or tostring(lease.epoch) ~= ARGV[2] then return 'stale_epoch' end
redis.call('RPUSH', KEYS[2], ARGV[3])
return 'ok'
"#,
            )
        });
        let status: String = self
            .pool
            .invoke_script(
                script,
                vec![self.leader_key(), self.node_commands_key(node_id)],
                vec![leader_id.to_owned(), epoch.to_string(), encode(command)?],
            )
            .await?;
        if status != "ok" {
            return Err(invalid(format!("dispatch_command rejected: {status}")));
        }
        Ok(())
    }

    pub async fn pop_command(&self, node_id: &str) -> Result<Option<NodeCommand>> {
        let raw: Option<String> = self
            .pool
            .query_command(redis::cmd("LPOP").arg(self.node_commands_key(node_id)).clone())
            .await?;
        raw.as_deref().map(decode).transpose()
    }

    fn receipt_key(&self, command_id: &str) -> String {
        format!("omni:cluster:{}:receipt:{command_id}", self.namespace)
    }

    pub async fn publish_receipt(&self, receipt: &CommandReceipt) -> Result<()> {
        let encoded = encode(receipt)?;
        let _: String = self
            .pool
            .query_command(
                redis::cmd("SET")
                    .arg(self.receipt_key(&receipt.command_id))
                    .arg(&encoded)
                    .arg("EX")
                    .arg(3600)
                    .clone(),
            )
            .await?;
        Ok(())
    }

    pub async fn get_receipt(&self, command_id: &str) -> Result<Option<CommandReceipt>> {
        let direct: Option<String> = self
            .pool
            .query_command(redis::cmd("GET").arg(self.receipt_key(command_id)).clone())
            .await?;
        direct.as_deref().map(decode).transpose()
    }

    pub async fn report_node_processes(
        &self,
        node_id: &str,
        records: &[ProcessStatusRecord],
        ttl_seconds: u64,
    ) -> Result<()> {
        if node_id.is_empty() {
            return Err(invalid("node_id is required"));
        }
        let ttl = ttl_seconds.max(crate::hyperparams::discovery::CLUSTER_SCHEDULER_MIN_NODE_TTL_S);
        let _: String = self
            .pool
            .query_command(
                redis::cmd("SET")
                    .arg(self.node_processes_key(node_id))
                    .arg(encode(records)?)
                    .arg("EX")
                    .arg(ttl)
                    .clone(),
            )
            .await?;
        Ok(())
    }

    pub async fn get_node_processes(&self, node_id: &str) -> Result<Vec<ProcessStatusRecord>> {
        let raw: Option<String> = self
            .pool
            .query_command(
                redis::cmd("GET")
                    .arg(self.node_processes_key(node_id))
                    .clone(),
            )
            .await?;
        match raw {
            Some(raw) => decode(&raw),
            None => Ok(Vec::new()),
        }
    }

    pub async fn list_degraded_since(&self) -> Result<BTreeMap<String, u64>> {
        let raw: BTreeMap<String, String> = self
            .pool
            .query_command(redis::cmd("HGETALL").arg(self.degraded_since_key()).clone())
            .await?;
        let mut out = BTreeMap::new();
        for (k, v) in raw {
            if let Ok(ts) = v.parse::<u64>() {
                out.insert(k, ts);
            }
        }
        Ok(out)
    }

    /// Mark a physical node as gracefully draining (triggered by SIGTERM, preStop hook,
    /// operator command, or Leader scale-in). Immediately excludes the node from new
    /// allocations and alerts the Leader to drain all Gangs touching this node.
    pub async fn mark_node_draining(&self, notice: &NodeDrainNotice) -> Result<()> {
        if notice.node_id.is_empty() {
            return Err(invalid("node_id is required for draining notice"));
        }
        let _: i64 = self
            .pool
            .query_command(
                redis::cmd("HSET")
                    .arg(self.draining_nodes_key())
                    .arg(&notice.node_id)
                    .arg(encode(notice)?)
                    .clone(),
            )
            .await?;
        Ok(())
    }

    pub async fn clear_node_draining(&self, node_id: &str) -> Result<()> {
        if node_id.is_empty() {
            return Ok(());
        }
        let _: i64 = self
            .pool
            .query_command(
                redis::cmd("HDEL")
                    .arg(self.draining_nodes_key())
                    .arg(node_id)
                    .clone(),
            )
            .await?;
        Ok(())
    }

    pub async fn list_draining_nodes(&self) -> Result<BTreeMap<String, NodeDrainNotice>> {
        let raw: BTreeMap<String, String> = self
            .pool
            .query_command(redis::cmd("HGETALL").arg(self.draining_nodes_key()).clone())
            .await?;
        let mut out = BTreeMap::new();
        for (node_id, encoded) in raw {
            if let Ok(parsed) = decode::<NodeDrainNotice>(&encoded) {
                out.insert(node_id, parsed);
            }
        }
        Ok(out)
    }

    /// Atomically remove a gracefully departed node from Redis inventory so surviving
    /// peers do not wait for the heartbeat TTL before reclaiming or replanning.
    pub async fn deregister_node(&self, node_id: &str) -> Result<()> {
        if node_id.is_empty() {
            return Ok(());
        }
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| {
            redis::Script::new(
                r#"
redis.call('DEL', KEYS[1])
redis.call('SREM', KEYS[2], ARGV[1])
redis.call('DEL', KEYS[3])
local referenced = false
local all = redis.call('HVALS', KEYS[4])
for _, raw in ipairs(all) do
  local ok, alloc = pcall(cjson.decode, raw)
  if ok and alloc and alloc.bundles then
    for _, bundle in ipairs(alloc.bundles) do
      if bundle.node_id == ARGV[1] then
        referenced = true
        break
      end
    end
  end
  if referenced then break end
end
if not referenced then
  redis.call('HDEL', KEYS[5], ARGV[1])
end
return 1
"#,
            )
        });
        let _: i64 = self
            .pool
            .invoke_script(
                script,
                vec![
                    self.node_key(node_id),
                    self.nodes_set_key(),
                    self.node_processes_key(node_id),
                    self.allocations_key(),
                    self.draining_nodes_key(),
                ],
                vec![node_id.to_owned()],
            )
            .await?;
        Ok(())
    }

    /// Leader-fenced publication of generic per-node deletion-cost hints into Redis.
    pub async fn set_deletion_costs(
        &self,
        leader_id: &str,
        epoch: u64,
        costs: &BTreeMap<String, i32>,
    ) -> Result<()> {
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| {
            redis::Script::new(
                r#"
local cur = redis.call('GET', KEYS[1])
if not cur then return 'not_leader' end
local lease = cjson.decode(cur)
if lease.leader_id ~= ARGV[1] or tostring(lease.epoch) ~= ARGV[2] then return 'stale_epoch' end
redis.call('SET', KEYS[2], ARGV[3])
return 'ok'
"#,
            )
        });
        let status: String = self
            .pool
            .invoke_script(
                script,
                vec![self.leader_key(), self.deletion_costs_key()],
                vec![leader_id.to_owned(), epoch.to_string(), encode(costs)?],
            )
            .await?;
        if status != "ok" {
            return Err(invalid(format!("set_deletion_costs rejected: {status}")));
        }
        Ok(())
    }

    pub async fn get_deletion_costs(&self) -> Result<BTreeMap<String, i32>> {
        let raw: Option<String> = self
            .pool
            .query_command(redis::cmd("GET").arg(self.deletion_costs_key()).clone())
            .await?;
        match raw {
            Some(encoded) => decode(&encoded),
            None => Ok(BTreeMap::new()),
        }
    }

    /// Leader-fenced synchronization of degraded allocations whose bundles reference
    /// dead or draining nodes. Persists first-observed timestamps in Redis so Leader
    /// failover preserves grace-window progress without false restarts.
    pub async fn sync_degraded_allocations(
        &self,
        leader_id: &str,
        epoch: u64,
        now_ts: u64,
        grace_seconds: u64,
    ) -> Result<Vec<DegradedAllocation>> {
        let live = self.live_nodes().await?;
        let draining = self.list_draining_nodes().await?;
        let allocs = self.list_allocations().await?;
        let prev = self.list_degraded_since().await?;
        let (degraded, next_since) =
            detect_degraded_allocations_with_draining(&allocs, &live, &draining, &prev, now_ts, grace_seconds);
        let stale_draining: Vec<String> = if !draining.is_empty() {
            let live_set: BTreeSet<&str> = live.iter().map(|n| n.node_id.as_str()).collect();
            let referenced_set: BTreeSet<&str> = allocs
                .values()
                .flat_map(|alloc| alloc.bundles.iter().map(|b| b.node_id.as_str()))
                .collect();
            draining
                .keys()
                .filter(|nid| !live_set.contains(nid.as_str()) && !referenced_set.contains(nid.as_str()))
                .cloned()
                .collect()
        } else {
            Vec::new()
        };
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| {
            redis::Script::new(
                r#"
local cur = redis.call('GET', KEYS[1])
if not cur then return 'not_leader' end
local lease = cjson.decode(cur)
if lease.leader_id ~= ARGV[1] or tostring(lease.epoch) ~= ARGV[2] then return 'stale_epoch' end
redis.call('DEL', KEYS[2])
local next_map = cjson.decode(ARGV[3])
for k, v in pairs(next_map) do
  redis.call('HSET', KEYS[2], k, tostring(v))
end
local stale = cjson.decode(ARGV[4])
for _, nid in ipairs(stale) do
  redis.call('HDEL', KEYS[3], nid)
end
return 'ok'
"#,
            )
        });
        let status: String = self
            .pool
            .invoke_script(
                script,
                vec![
                    self.leader_key(),
                    self.degraded_since_key(),
                    self.draining_nodes_key(),
                ],
                vec![
                    leader_id.to_owned(),
                    epoch.to_string(),
                    encode(&next_since)?,
                    encode(&stale_draining)?,
                ],
            )
            .await?;
        if status != "ok" {
            return Err(invalid(format!("sync_degraded_allocations rejected: {status}")));
        }
        Ok(degraded)
    }

    /// Leader-fenced atomic eviction of a drained degraded `GangAllocation`,
    /// returning surviving nodes' devices and CPUs to the cluster free pool.
    pub async fn force_evict_degraded_allocation(
        &self,
        leader_id: &str,
        epoch: u64,
        allocation_id: &str,
    ) -> Result<()> {
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| {
            redis::Script::new(
                r#"
local cur = redis.call('GET', KEYS[1])
if not cur then return 'not_leader' end
local lease = cjson.decode(cur)
if lease.leader_id ~= ARGV[1] or tostring(lease.epoch) ~= ARGV[2] then return 'stale_epoch' end
redis.call('HDEL', KEYS[2], ARGV[3])
redis.call('HDEL', KEYS[3], ARGV[3])
return 'ok'
"#,
            )
        });
        let status: String = self
            .pool
            .invoke_script(
                script,
                vec![
                    self.leader_key(),
                    self.allocations_key(),
                    self.degraded_since_key(),
                ],
                vec![
                    leader_id.to_owned(),
                    epoch.to_string(),
                    allocation_id.to_owned(),
                ],
            )
            .await?;
        if status != "ok" {
            return Err(invalid(format!(
                "force_evict_degraded_allocation rejected: {status}"
            )));
        }
        Ok(())
    }

    pub async fn set_allocation_policy(&self, policy: &ClusterAllocationPolicy) -> Result<()> {
        policy.validate()?;
        let _: String = self
            .pool
            .query_command(
                redis::cmd("SET")
                    .arg(self.allocation_policy_key())
                    .arg(encode(policy)?)
                    .clone(),
            )
            .await?;
        Ok(())
    }

    pub async fn get_allocation_policy(&self) -> Result<Option<ClusterAllocationPolicy>> {
        let raw: Option<String> = self
            .pool
            .query_command(redis::cmd("GET").arg(self.allocation_policy_key()).clone())
            .await?;
        raw.as_deref().map(decode).transpose()
    }

    pub async fn cluster_pool_snapshot(&self, now_ts: u64) -> Result<ClusterPoolSnapshot> {
        let (leader, live, allocs, prev_degraded, policy, draining_map, node_deletion_costs) = tokio::try_join!(
            self.current_leader(),
            self.live_nodes(),
            self.list_allocations(),
            self.list_degraded_since(),
            self.get_allocation_policy(),
            self.list_draining_nodes(),
            self.get_deletion_costs(),
        )?;
        let grace = policy
            .as_ref()
            .map(|p| p.node_evict_grace_seconds)
            .unwrap_or_else(default_evict_grace_seconds);
        let (degraded_allocations, _) =
            detect_degraded_allocations_with_draining(&allocs, &live, &draining_map, &prev_degraded, now_ts, grace);
        let degraded_ids: BTreeSet<&str> = degraded_allocations
            .iter()
            .map(|d| d.allocation_id.as_str())
            .collect();

        let mut occ_devs: BTreeMap<String, BTreeSet<u32>> = BTreeMap::new();
        let mut occ_cpu: BTreeMap<String, u64> = BTreeMap::new();
        let mut healthy_by_group: BTreeMap<String, usize> = BTreeMap::new();
        let mut degraded_by_group: BTreeMap<String, usize> = BTreeMap::new();
        for (alloc_id, alloc) in &allocs {
            record_allocation_occupancy(alloc, &mut occ_devs, &mut occ_cpu);
            if degraded_ids.contains(alloc_id.as_str()) {
                *degraded_by_group.entry(alloc.group_name.clone()).or_insert(0) += 1;
            } else {
                *healthy_by_group.entry(alloc.group_name.clone()).or_insert(0) += 1;
            }
        }

        let mut accel_total = 0usize;
        let mut accel_used = 0usize;
        let mut nodes = Vec::with_capacity(live.len());
        for node in &live {
            let total = node.accelerator_ids.len();
            let used = occ_devs
                .get(&node.node_id)
                .map(|set| {
                    node.accelerator_ids
                        .iter()
                        .filter(|id| set.contains(id))
                        .count()
                })
                .unwrap_or(0);
            let free = total.saturating_sub(used);
            let cpu_used = occ_cpu.get(&node.node_id).copied().unwrap_or(0);
            let cpu_free = node.cpu_microcores.saturating_sub(cpu_used);
            accel_total += total;
            accel_used += used;
            nodes.push(NodePoolSummary {
                node_id: node.node_id.clone(),
                host_ip: node.host_ip.clone(),
                accelerator_kind: node.accelerator_kind.clone(),
                accelerators_total: total,
                accelerators_used: used,
                accelerators_free: free,
                cpu_microcores_total: node.cpu_microcores,
                cpu_microcores_used: cpu_used,
                cpu_microcores_free: cpu_free,
                labels: node.labels.clone(),
                heartbeat_ts: node.heartbeat_ts,
            });
        }

        let mut group_quotas = Vec::new();
        if let Some(pol) = &policy {
            for spec in &pol.groups {
                group_quotas.push(GroupQuotaSummary {
                    group_name: spec.group_name.clone(),
                    current: healthy_by_group.get(&spec.group_name).copied().unwrap_or(0),
                    degraded: degraded_by_group.get(&spec.group_name).copied().unwrap_or(0),
                    min_group_count: spec.min_group_count,
                    max_group_count: spec.max_group_count,
                    target_ratio: spec.target_ratio,
                    priority: spec.priority,
                    nodes_needed: spec.nodes_needed,
                    accelerators_per_node: spec.accelerators_per_node,
                    accelerator_kind: spec.accelerator_kind.clone(),
                });
            }
        }

        Ok(ClusterPoolSnapshot {
            namespace: self.namespace.clone(),
            leader,
            nodes_alive: nodes.len(),
            accelerators_total: accel_total,
            accelerators_used: accel_used,
            accelerators_free: accel_total.saturating_sub(accel_used),
            nodes,
            allocations_total: allocs.len(),
            degraded_allocations,
            allocation_policy: policy,
            group_quotas,
            draining_nodes: draining_map.into_values().collect(),
            node_deletion_costs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_node(id: &str, ip: &str, gpus: usize) -> NodeDescriptor {
        NodeDescriptor {
            node_id: id.into(),
            host_ip: ip.into(),
            cpu_microcores: 64_000_000,
            accelerator_kind: "GPU".into(),
            accelerator_ids: (0..gpus as u32).collect(),
            labels: BTreeMap::new(),
            heartbeat_ts: 100,
        }
    }

    #[test]
    fn plans_ep32_gang_across_four_8gpu_nodes_and_preserves_whole_nodes_for_small_jobs() {
        let nodes = vec![
            make_node("n0", "10.0.0.1", 8),
            make_node("n1", "10.0.0.2", 8),
            make_node("n2", "10.0.0.3", 8),
            make_node("n3", "10.0.0.4", 8),
            make_node("n4", "10.0.0.5", 8),
        ];
        // Partially occupy n4 (2 GPUs used, 6 free)
        let mut occupied_devs: BTreeMap<String, BTreeSet<u32>> = BTreeMap::new();
        occupied_devs.insert("n4".into(), [0, 1].into_iter().collect());
        let occupied_cpu = BTreeMap::new();

        // Small 2-GPU request should pack onto partially used n4 instead of fragmenting n0..n3
        let small_req = GangRequest {
            allocation_id: "small-0".into(),
            group_name: "encoder".into(),
            nodes_needed: 1,
            accelerators_per_node: 2,
            cpu_microcores_per_node: 4_000_000,
            accelerator_kind: "GPU".into(),
            service_version: None,
            preferred_nodes: vec![],
            placement_strategy: None,
        };
        let small = plan_gang_allocation(&small_req, &nodes, &occupied_devs, &occupied_cpu, 1).unwrap();
        assert_eq!(small.bundles.len(), 1);
        assert_eq!(small.bundles[0].node_id, "n4");
        assert_eq!(small.bundles[0].accelerator_ids, vec![2, 3]);

        // Record small allocation, then allocate EP32 (4 nodes x 8 GPUs) on n0..n3
        occupied_devs.get_mut("n4").unwrap().extend([2, 3]);
        let ep32_req = GangRequest {
            allocation_id: "ep32-0".into(),
            group_name: "decode".into(),
            nodes_needed: 4,
            accelerators_per_node: 8,
            cpu_microcores_per_node: 16_000_000,
            accelerator_kind: "GPU".into(),
            service_version: None,
            preferred_nodes: vec![],
            placement_strategy: None,
        };
        let ep32 = plan_gang_allocation(&ep32_req, &nodes, &occupied_devs, &occupied_cpu, 1).unwrap();
        assert_eq!(ep32.bundles.len(), 4);
        let picked: Vec<&str> = ep32.bundles.iter().map(|b| b.node_id.as_str()).collect();
        assert_eq!(picked, vec!["n0", "n1", "n2", "n3"]);
        assert!(ep32.bundles.iter().all(|b| b.accelerator_ids.len() == 8));
    }

    #[test]
    fn plans_multi_bundle_pack_and_soft_spread_on_single_multi_gpu_node() {
        let nodes = vec![make_node("decode-0", "10.0.0.2", 2)];
        let occupied_devs = BTreeMap::new();
        let occupied_cpu = BTreeMap::new();
        for strategy in ["PACK", "STRICT_PACK", "SPREAD"] {
            let req = GangRequest {
                allocation_id: format!("p1d2-{strategy}"),
                group_name: "decode".into(),
                nodes_needed: 2,
                accelerators_per_node: 1,
                cpu_microcores_per_node: 2_000_000,
                accelerator_kind: "GPU".into(),
                service_version: None,
                preferred_nodes: vec![],
                placement_strategy: Some(strategy.into()),
            };
            let plan = plan_gang_allocation(&req, &nodes, &occupied_devs, &occupied_cpu, 1).unwrap();
            assert_eq!(plan.bundles.len(), 2);
            assert_eq!(plan.bundles[0].node_id, "decode-0");
            assert_eq!(plan.bundles[0].accelerator_ids, vec![0]);
            assert_eq!(plan.bundles[1].node_id, "decode-0");
            assert_eq!(plan.bundles[1].accelerator_ids, vec![1]);
        }
        let strict_spread = GangRequest {
            allocation_id: "p1d2-strict-spread".into(),
            group_name: "decode".into(),
            nodes_needed: 2,
            accelerators_per_node: 1,
            cpu_microcores_per_node: 2_000_000,
            accelerator_kind: "GPU".into(),
            service_version: None,
            preferred_nodes: vec![],
            placement_strategy: Some("STRICT_SPREAD".into()),
        };
        assert!(plan_gang_allocation(&strict_spread, &nodes, &occupied_devs, &occupied_cpu, 1).is_err());

        let two_nodes = vec![make_node("n0", "10.0.0.1", 2), make_node("n1", "10.0.0.2", 2)];
        let pack_spill = plan_gang_allocation(
            &GangRequest {
                allocation_id: "pack-spill".into(),
                group_name: "decode".into(),
                nodes_needed: 3,
                accelerators_per_node: 1,
                cpu_microcores_per_node: 2_000_000,
                accelerator_kind: "GPU".into(),
                service_version: None,
                preferred_nodes: vec![],
                placement_strategy: Some("PACK".into()),
            },
            &two_nodes,
            &occupied_devs,
            &occupied_cpu,
            1,
        )
        .unwrap();
        let pack_hosts: Vec<&str> = pack_spill.bundles.iter().map(|b| b.node_id.as_str()).collect();
        assert_eq!(pack_hosts, vec!["n0", "n0", "n1"]);

        let soft_spread = plan_gang_allocation(
            &GangRequest {
                allocation_id: "soft-spread".into(),
                group_name: "decode".into(),
                nodes_needed: 3,
                accelerators_per_node: 1,
                cpu_microcores_per_node: 2_000_000,
                accelerator_kind: "GPU".into(),
                service_version: None,
                preferred_nodes: vec![],
                placement_strategy: Some("SPREAD".into()),
            },
            &two_nodes,
            &occupied_devs,
            &occupied_cpu,
            1,
        )
        .unwrap();
        let spread_hosts: Vec<&str> = soft_spread.bundles.iter().map(|b| b.node_id.as_str()).collect();
        assert_eq!(spread_hosts, vec!["n0", "n1", "n0"]);
    }

    #[test]
    fn detects_degraded_multi_node_gang_with_grace_window_and_recovery_reset() {
        let nodes_all = vec![make_node("n0", "10.0.0.1", 8), make_node("n1", "10.0.0.2", 8)];
        let nodes_n1_dead = vec![make_node("n0", "10.0.0.1", 8)];
        let alloc = GangAllocation {
            allocation_id: "pg_decode_0".into(),
            group_name: "decode_group".into(),
            epoch: 3,
            service_version: None,
            bundles: vec![
                BundleAllocation {
                    bundle_index: 0,
                    node_id: "n0".into(),
                    host_ip: "10.0.0.1".into(),
                    cpu_microcores: 8_000_000,
                    accelerator_kind: "GPU".into(),
                    accelerator_ids: vec![0, 1, 2, 3],
                },
                BundleAllocation {
                    bundle_index: 1,
                    node_id: "n1".into(),
                    host_ip: "10.0.0.2".into(),
                    cpu_microcores: 8_000_000,
                    accelerator_kind: "GPU".into(),
                    accelerator_ids: vec![0, 1, 2, 3],
                },
            ],
            attached_members: BTreeSet::new(),
        };
        let mut allocs = BTreeMap::new();
        allocs.insert(alloc.allocation_id.clone(), alloc);

        // First observation at t=100: degraded, grace=30 -> not ready yet.
        let (deg1, since1) = detect_degraded_allocations(&allocs, &nodes_n1_dead, &BTreeMap::new(), 100, 30);
        assert_eq!(deg1.len(), 1);
        assert_eq!(deg1[0].dead_nodes, vec!["n1"]);
        assert_eq!(deg1[0].surviving_nodes, vec!["n0"]);
        assert!(!deg1[0].ready_for_eviction);
        assert_eq!(since1.get("pg_decode_0"), Some(&100));

        // Transient recovery at t=115 clears timer.
        let (deg_rec, since_rec) = detect_degraded_allocations(&allocs, &nodes_all, &since1, 115, 30);
        assert!(deg_rec.is_empty());
        assert!(since_rec.is_empty());

        // Sustained outage from t=100 -> t=130 triggers eviction.
        let (deg2, _) = detect_degraded_allocations(&allocs, &nodes_n1_dead, &since1, 130, 30);
        assert_eq!(deg2.len(), 1);
        assert!(deg2[0].ready_for_eviction);
        assert_eq!(deg2[0].degraded_for_seconds, 30);
    }

    #[test]
    fn plans_two_phase_floor_then_dhondt_ratio_on_raw_machine_pool_and_reclaim() {
        let spec = |name: &str, min: usize, max: Option<usize>, ratio: f64, priority: i32| {
            ResourceGroupSpec {
                group_name: name.into(),
                nodes_needed: 1,
                accelerators_per_node: 8,
                cpu_microcores_per_node: 16_000_000,
                accelerator_kind: "GPU".into(),
                placement_strategy: Some("STRICT_SPREAD".into()),
                label_selector: BTreeMap::new(),
                min_group_count: min,
                max_group_count: max,
                target_ratio: ratio,
                priority,
            }
        };
        let policy = ClusterAllocationPolicy {
            mode: AllocationMode::RatioAuto,
            node_evict_grace_seconds: 30,
            reconcile_cooldown_seconds: 5,
            service_version: None,
            groups: vec![
                spec("prefill_group", 1, None, 2.0, 20),
                spec("decode_group", 1, None, 2.0, 30),
                spec("long_prefill_group", 0, Some(2), 1.0, 10),
            ],
        };

        // 2 raw nodes -> only floors met (1 decode, 1 prefill, 0 long_prefill).
        let nodes2: Vec<_> = (0..2).map(|i| make_node(&format!("n{i}"), &format!("10.0.0.{i}"), 8)).collect();
        let p2 = plan_cluster_allocations(&policy, &nodes2, &BTreeMap::new(), 1).unwrap();
        assert_eq!(p2.group_counts_after["decode_group"], 1);
        assert_eq!(p2.group_counts_after["prefill_group"], 1);
        assert_eq!(p2.group_counts_after["long_prefill_group"], 0);
        assert!(p2.unmet_floors.is_empty());

        // 5 raw nodes -> exact 2:2:1 proportional fill.
        let nodes5: Vec<_> = (0..5).map(|i| make_node(&format!("n{i}"), &format!("10.0.0.{i}"), 8)).collect();
        let p5 = plan_cluster_allocations(&policy, &nodes5, &BTreeMap::new(), 1).unwrap();
        assert_eq!(p5.group_counts_after["prefill_group"], 2);
        assert_eq!(p5.group_counts_after["decode_group"], 2);
        assert_eq!(p5.group_counts_after["long_prefill_group"], 1);

        // 12 raw nodes -> long_prefill capped at max_group_count=2; rest split 5:5.
        let nodes12: Vec<_> = (0..12).map(|i| make_node(&format!("n{i}"), &format!("10.0.0.{i}"), 8)).collect();
        let p12 = plan_cluster_allocations(&policy, &nodes12, &BTreeMap::new(), 1).unwrap();
        assert_eq!(p12.group_counts_after["long_prefill_group"], 2);
        assert_eq!(p12.group_counts_after["decode_group"], 5);
        assert_eq!(p12.group_counts_after["prefill_group"], 5);

        // Simulate 1 decode node dying and getting evicted from the 5-node cluster,
        // then a replacement node joining: reconciler refills decode_group back to 2.
        let mut existing: BTreeMap<String, GangAllocation> = p5
            .planned
            .into_iter()
            .map(|a| (a.allocation_id.clone(), a))
            .collect();
        let evicted_id = existing
            .values()
            .find(|a| a.group_name == "decode_group")
            .unwrap()
            .allocation_id
            .clone();
        let dead_node = existing.remove(&evicted_id).unwrap().bundles[0].node_id.clone();
        let mut nodes_after_rejoin: Vec<_> = nodes5
            .into_iter()
            .filter(|n| n.node_id != dead_node)
            .collect();
        nodes_after_rejoin.push(make_node("n5_new", "10.0.0.99", 8));
        let refill = plan_cluster_allocations(&policy, &nodes_after_rejoin, &existing, 2).unwrap();
        assert_eq!(refill.planned.len(), 1);
        assert_eq!(refill.planned[0].group_name, "decode_group");
        assert_eq!(refill.planned[0].allocation_id, evicted_id);
        assert_eq!(refill.planned[0].bundles[0].node_id, "n5_new");
    }

    #[test]
    fn reserves_freed_surviving_node_for_unmet_multinode_floor_without_starvation() {
        let policy = ClusterAllocationPolicy {
            mode: AllocationMode::RatioAuto,
            node_evict_grace_seconds: 30,
            reconcile_cooldown_seconds: 5,
            service_version: None,
            groups: vec![
                ResourceGroupSpec {
                    group_name: "decode_2node".into(),
                    nodes_needed: 2,
                    accelerators_per_node: 8,
                    cpu_microcores_per_node: 8_000_000,
                    accelerator_kind: "GPU".into(),
                    placement_strategy: Some("STRICT_SPREAD".into()),
                    label_selector: BTreeMap::new(),
                    min_group_count: 1,
                    max_group_count: None,
                    target_ratio: 1.0,
                    priority: 30,
                },
                ResourceGroupSpec {
                    group_name: "prefill_1node".into(),
                    nodes_needed: 1,
                    accelerators_per_node: 8,
                    cpu_microcores_per_node: 8_000_000,
                    accelerator_kind: "GPU".into(),
                    placement_strategy: Some("STRICT_SPREAD".into()),
                    label_selector: BTreeMap::new(),
                    min_group_count: 1,
                    max_group_count: None,
                    target_ratio: 2.0,
                    priority: 20,
                },
            ],
        };
        // 2 nodes total: 1 already occupied by prefill_1node, 1 surviving node free while decode_2node floor is unmet.
        let nodes = vec![make_node("n0", "10.0.0.1", 8), make_node("n1", "10.0.0.2", 8)];
        let mut existing = BTreeMap::new();
        existing.insert(
            "pg_prefill_1node_0".into(),
            GangAllocation {
                allocation_id: "pg_prefill_1node_0".into(),
                group_name: "prefill_1node".into(),
                epoch: 1,
                service_version: None,
                bundles: vec![BundleAllocation {
                    bundle_index: 0,
                    node_id: "n0".into(),
                    host_ip: "10.0.0.1".into(),
                    cpu_microcores: 8_000_000,
                    accelerator_kind: "GPU".into(),
                    accelerator_ids: (0..8).collect(),
                }],
                attached_members: BTreeSet::new(),
            },
        );
        let wait_plan = plan_cluster_allocations(&policy, &nodes, &existing, 2).unwrap();
        assert!(wait_plan.planned.is_empty(), "must not starve unmet decode_2node floor");
        assert_eq!(wait_plan.unmet_floors.get("decode_2node"), Some(&1));

        // Single replacement node joins -> decode_2node immediately recovers on (n1, n2).
        let mut nodes_recovered = nodes;
        nodes_recovered.push(make_node("n2", "10.0.0.3", 8));
        let recover_plan = plan_cluster_allocations(&policy, &nodes_recovered, &existing, 3).unwrap();
        assert_eq!(recover_plan.planned.len(), 1);
        assert_eq!(recover_plan.planned[0].group_name, "decode_2node");
        assert!(recover_plan.unmet_floors.is_empty());
    }

    #[test]
    fn matches_label_selector_supports_exact_negation_and_set_operators() {
        assert!(matches_label_selector(Some("prefill"), "prefill"));
        assert!(!matches_label_selector(Some("decode"), "prefill"));
        assert!(matches_label_selector(Some("decode"), "!prefill"));
        assert!(matches_label_selector(None, "!prefill"));
        assert!(!matches_label_selector(Some("prefill"), "!prefill"));
        assert!(matches_label_selector(Some("a"), "in(a, b, c)"));
        assert!(!matches_label_selector(Some("d"), "in(a, b, c)"));
        assert!(matches_label_selector(Some("d"), "!in(a, b)"));
        assert!(!matches_label_selector(None, "!in(a, b)"));
        assert!(!matches_label_selector(Some("b"), "!in(a, b)"));
    }

    #[test]
    fn plan_cluster_allocations_prefers_specific_label_selectors_at_equal_priority() {
        let mut node_special = make_node("n0", "10.0.0.1", 8);
        node_special.labels.insert("zone".into(), "nvlink".into());
        let node_generic = make_node("n1", "10.0.0.2", 8);
        let policy = ClusterAllocationPolicy {
            mode: AllocationMode::RatioAuto,
            node_evict_grace_seconds: 30,
            reconcile_cooldown_seconds: 5,
            service_version: None,
            groups: vec![
                ResourceGroupSpec {
                    group_name: "any_group".into(),
                    nodes_needed: 1,
                    accelerators_per_node: 8,
                    cpu_microcores_per_node: 4_000_000,
                    accelerator_kind: "GPU".into(),
                    placement_strategy: Some("STRICT_SPREAD".into()),
                    label_selector: BTreeMap::new(),
                    min_group_count: 1,
                    max_group_count: Some(1),
                    target_ratio: 1.0,
                    priority: 50,
                },
                ResourceGroupSpec {
                    group_name: "nvlink_group".into(),
                    nodes_needed: 1,
                    accelerators_per_node: 8,
                    cpu_microcores_per_node: 4_000_000,
                    accelerator_kind: "GPU".into(),
                    placement_strategy: Some("STRICT_SPREAD".into()),
                    label_selector: BTreeMap::from([("zone".into(), "nvlink".into())]),
                    min_group_count: 1,
                    max_group_count: Some(1),
                    target_ratio: 1.0,
                    priority: 50,
                },
            ],
        };
        let plan = plan_cluster_allocations(&policy, &[node_special, node_generic], &BTreeMap::new(), 1).unwrap();
        assert!(plan.unmet_floors.is_empty());
        assert_eq!(plan.planned.len(), 2);
        let nvlink_alloc = plan.planned.iter().find(|a| a.group_name == "nvlink_group").unwrap();
        let any_alloc = plan.planned.iter().find(|a| a.group_name == "any_group").unwrap();
        assert_eq!(nvlink_alloc.bundles[0].node_id, "n0");
        assert_eq!(any_alloc.bundles[0].node_id, "n1");
    }

    #[test]
    fn scale_in_planner_respects_floors_and_evicts_cold_idle_surplus_gangs_first() {
        let nodes = vec![
            make_node("n0", "10.0.0.1", 8),
            make_node("n1", "10.0.0.2", 8),
            make_node("n2", "10.0.0.3", 8),
            make_node("n3", "10.0.0.4", 8),
        ];
        let policy = ClusterAllocationPolicy {
            mode: AllocationMode::RatioAuto,
            node_evict_grace_seconds: 30,
            reconcile_cooldown_seconds: 5,
            service_version: None,
            groups: vec![
                ResourceGroupSpec {
                    group_name: "prefill".into(),
                    nodes_needed: 1,
                    accelerators_per_node: 8,
                    cpu_microcores_per_node: 4_000_000,
                    accelerator_kind: "GPU".into(),
                    placement_strategy: Some("STRICT_PACK".into()),
                    label_selector: BTreeMap::new(),
                    min_group_count: 1,
                    max_group_count: None,
                    target_ratio: 1.0,
                    priority: 50,
                },
                ResourceGroupSpec {
                    group_name: "decode".into(),
                    nodes_needed: 1,
                    accelerators_per_node: 8,
                    cpu_microcores_per_node: 4_000_000,
                    accelerator_kind: "GPU".into(),
                    placement_strategy: Some("STRICT_PACK".into()),
                    label_selector: BTreeMap::new(),
                    min_group_count: 1,
                    max_group_count: None,
                    target_ratio: 1.0,
                    priority: 60,
                },
            ],
        };
        let mk_alloc = |id: &str, group: &str, node: &str, ip: &str| GangAllocation {
            allocation_id: id.into(),
            group_name: group.into(),
            epoch: 1,
            service_version: None,
            bundles: vec![BundleAllocation {
                bundle_index: 0,
                node_id: node.into(),
                host_ip: ip.into(),
                cpu_microcores: 4_000_000,
                accelerator_kind: "GPU".into(),
                accelerator_ids: (0..8).collect(),
            }],
            attached_members: BTreeSet::new(),
        };
        // 3 prefill (surplus, floor=1) + 1 decode (at floor=1 -> MUST NOT be evicted).
        let existing = BTreeMap::from([
            ("pg_prefill_0".into(), mk_alloc("pg_prefill_0", "prefill", "n0", "10.0.0.1")),
            ("pg_prefill_1".into(), mk_alloc("pg_prefill_1", "prefill", "n1", "10.0.0.2")),
            ("pg_prefill_2".into(), mk_alloc("pg_prefill_2", "prefill", "n2", "10.0.0.3")),
            ("pg_decode_0".into(), mk_alloc("pg_decode_0", "decode", "n3", "10.0.0.4")),
        ]);
        // p0: busy (5 running), p1: idle + hot exclusive cache, p2: idle + cold cache -> p2 must win eviction!
        let loads = BTreeMap::from([
            (
                "pg_prefill_0".into(),
                AllocationLoadState {
                    running_requests: 5,
                    queued_requests: 2,
                    active_sessions: 3,
                    cache_hotness: 0.4,
                    exclusive_cache_ratio: 0.2,
                    protected: false,
                },
            ),
            (
                "pg_prefill_1".into(),
                AllocationLoadState {
                    running_requests: 0,
                    queued_requests: 0,
                    active_sessions: 0,
                    cache_hotness: 0.9,
                    exclusive_cache_ratio: 0.85,
                    protected: false,
                },
            ),
            (
                "pg_prefill_2".into(),
                AllocationLoadState {
                    running_requests: 0,
                    queued_requests: 0,
                    active_sessions: 0,
                    cache_hotness: 0.05,
                    exclusive_cache_ratio: 0.0,
                    protected: false,
                },
            ),
            ("pg_decode_0".into(), AllocationLoadState::default()),
        ]);
        let plan = plan_cluster_scale_in(
            &policy,
            &nodes,
            &existing,
            &loads,
            &BTreeMap::new(),
            &ScaleInRequest {
                evict_allocation_count: 1,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(plan.floor_violations.is_empty());
        assert_eq!(plan.selected_allocations.len(), 1);
        assert_eq!(plan.selected_allocations[0].allocation_id, "pg_prefill_2");
        assert_eq!(plan.selected_node_ids, vec!["n2".to_string()]);
        // Selected victim node gets lowest (negative) deletion cost; floor-protected decode gets highest.
        assert!(plan.node_deletion_costs["n2"] < 0);
        assert!(plan.node_deletion_costs["n1"] < plan.node_deletion_costs["n0"]);
        assert!(plan.node_deletion_costs["n3"] >= 10_000);

        // Requesting eviction of 10 allocations must still stop at min_group_count floors (1 prefill + 1 decode).
        let capped = plan_cluster_scale_in(
            &policy,
            &nodes,
            &existing,
            &loads,
            &BTreeMap::new(),
            &ScaleInRequest {
                evict_allocation_count: 10,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(capped.selected_allocations.len(), 2);
        assert_eq!(capped.group_counts_after["prefill"], 1);
        assert_eq!(capped.group_counts_after["decode"], 1);
        assert_eq!(capped.selected_allocations[0].allocation_id, "pg_prefill_2");
        assert_eq!(capped.selected_allocations[1].allocation_id, "pg_prefill_1");
    }

    #[test]
    fn draining_node_immediately_marks_multinode_gang_for_drain_and_blocks_new_placements() {
        let nodes = vec![
            make_node("n0", "10.0.0.1", 8),
            make_node("n1", "10.0.0.2", 8),
            make_node("n2", "10.0.0.3", 8),
        ];
        let gang = GangAllocation {
            allocation_id: "pg_ep16_0".into(),
            group_name: "ep16".into(),
            epoch: 1,
            service_version: None,
            bundles: vec![
                BundleAllocation {
                    bundle_index: 0,
                    node_id: "n0".into(),
                    host_ip: "10.0.0.1".into(),
                    cpu_microcores: 4_000_000,
                    accelerator_kind: "GPU".into(),
                    accelerator_ids: (0..8).collect(),
                },
                BundleAllocation {
                    bundle_index: 1,
                    node_id: "n1".into(),
                    host_ip: "10.0.0.2".into(),
                    cpu_microcores: 4_000_000,
                    accelerator_kind: "GPU".into(),
                    accelerator_ids: (0..8).collect(),
                },
            ],
            attached_members: BTreeSet::new(),
        };
        let allocs = BTreeMap::from([("pg_ep16_0".into(), gang)]);
        let draining = BTreeMap::from([(
            "n1".into(),
            NodeDrainNotice {
                node_id: "n1".into(),
                reason: "sigterm".into(),
                requested_ts: 1000,
                deadline_ts: 1025,
                force: false,
            },
        )]);
        // Even with 30s fault grace window and 0s elapsed, draining triggers immediate eviction!
        let (degraded, _) = detect_degraded_allocations_with_draining(
            &allocs,
            &nodes,
            &draining,
            &BTreeMap::new(),
            1000,
            30,
        );
        assert_eq!(degraded.len(), 1);
        assert!(degraded[0].is_draining);
        assert!(degraded[0].ready_for_eviction);
        assert_eq!(degraded[0].draining_nodes, vec!["n1".to_string()]);
        assert_eq!(degraded[0].surviving_nodes, vec!["n0".to_string(), "n1".to_string()]);
        assert_eq!(degraded[0].drain_deadline_ts, Some(1025));

        // New placement must exclude draining node n1 and pick only n0/n2.
        let policy = ClusterAllocationPolicy {
            mode: AllocationMode::Manual,
            node_evict_grace_seconds: 30,
            reconcile_cooldown_seconds: 5,
            service_version: None,
            groups: vec![ResourceGroupSpec {
                group_name: "ep16".into(),
                nodes_needed: 2,
                accelerators_per_node: 8,
                cpu_microcores_per_node: 4_000_000,
                accelerator_kind: "GPU".into(),
                placement_strategy: Some("STRICT_SPREAD".into()),
                label_selector: BTreeMap::new(),
                min_group_count: 1,
                max_group_count: None,
                target_ratio: 1.0,
                priority: 50,
            }],
        };
        let replan = plan_cluster_allocations_excluding_draining(
            &policy,
            &nodes,
            &BTreeMap::new(),
            &draining,
            2,
        )
        .unwrap();
        assert_eq!(replan.planned.len(), 1);
        let placed_nodes: BTreeSet<&str> = replan.planned[0]
            .bundles
            .iter()
            .map(|b| b.node_id.as_str())
            .collect();
        assert_eq!(placed_nodes, BTreeSet::from(["n0", "n2"]));
    }

    #[test]
    fn redis_cluster_scheduler_enforces_draining_device_existence_fencing_and_receipts() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let dir = tempfile::tempdir().unwrap();
        let Ok(child) = std::process::Command::new("redis-server")
            .arg("--port")
            .arg(port.to_string())
            .arg("--bind")
            .arg("127.0.0.1")
            .arg("--save")
            .arg("")
            .arg("--appendonly")
            .arg("no")
            .arg("--dir")
            .arg(dir.path())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
        else {
            return;
        };
        struct Guard(std::process::Child);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
        let url = format!("redis://127.0.0.1:{port}/0");
        let mut ready = false;
        for _ in 0..50 {
            if let Ok(client) = redis::Client::open(url.as_str()) {
                if let Ok(mut conn) = client.get_connection() {
                    if redis::cmd("PING").query::<String>(&mut conn).as_deref() == Ok("PONG") {
                        ready = true;
                        break;
                    }
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let _guard = Guard(child);
        assert!(ready, "ephemeral redis-server failed to start");

        let sched = ClusterScheduler::connect(&url, "test-sched").unwrap();
        crate::support::task::block_on(async {
            let lease = sched
                .try_acquire_or_renew_leader("leader-a", 10_000)
                .await
                .unwrap()
                .expect("leader lease acquired");
            sched
                .heartbeat_node(
                    &NodeDescriptor {
                        node_id: "n0".into(),
                        host_ip: "10.0.0.1".into(),
                        cpu_microcores: 8_000_000,
                        accelerator_kind: "GPU".into(),
                        accelerator_ids: vec![0, 1],
                        labels: BTreeMap::new(),
                        heartbeat_ts: 1000,
                    },
                    60,
                )
                .await
                .unwrap();

            // 1. Missing device on node must be rejected by commit_gang_allocation Lua.
            let bad_dev = GangAllocation {
                allocation_id: "alloc-bad-dev".into(),
                group_name: "g".into(),
                epoch: lease.epoch,
                service_version: None,
                bundles: vec![BundleAllocation {
                    bundle_index: 0,
                    node_id: "n0".into(),
                    host_ip: "10.0.0.1".into(),
                    cpu_microcores: 1_000_000,
                    accelerator_kind: "GPU".into(),
                    accelerator_ids: vec![9],
                }],
                attached_members: BTreeSet::new(),
            };
            let err = sched
                .commit_gang_allocation(&lease.leader_id, &bad_dev)
                .await
                .unwrap_err();
            assert!(err.to_string().contains("device_missing"), "unexpected err: {err}");

            // 2. Draining node must be rejected by commit_gang_allocation Lua.
            sched
                .mark_node_draining(&NodeDrainNotice {
                    node_id: "n0".into(),
                    reason: "prestop".into(),
                    requested_ts: 1000,
                    deadline_ts: 1030,
                    force: false,
                })
                .await
                .unwrap();
            let on_draining = GangAllocation {
                allocation_id: "alloc-draining".into(),
                group_name: "g".into(),
                epoch: lease.epoch,
                service_version: None,
                bundles: vec![BundleAllocation {
                    bundle_index: 0,
                    node_id: "n0".into(),
                    host_ip: "10.0.0.1".into(),
                    cpu_microcores: 1_000_000,
                    accelerator_kind: "GPU".into(),
                    accelerator_ids: vec![0],
                }],
                attached_members: BTreeSet::new(),
            };
            let err = sched
                .commit_gang_allocation(&lease.leader_id, &on_draining)
                .await
                .unwrap_err();
            assert!(err.to_string().contains("node_draining"), "unexpected err: {err}");

            // 3. Stale leader in sync_degraded_allocations must NOT delete draining markers.
            sched
                .mark_node_draining(&NodeDrainNotice {
                    node_id: "ghost-node".into(),
                    reason: "prestop".into(),
                    requested_ts: 1000,
                    deadline_ts: 1030,
                    force: false,
                })
                .await
                .unwrap();
            let stale_res = sched
                .sync_degraded_allocations("stale-leader", lease.epoch, 1005, 30)
                .await;
            assert!(stale_res.is_err());
            let draining_after_stale = sched.list_draining_nodes().await.unwrap();
            assert!(draining_after_stale.contains_key("ghost-node"));

            // Active leader cleans up stale draining marker atomically.
            sched
                .sync_degraded_allocations(&lease.leader_id, lease.epoch, 1005, 30)
                .await
                .unwrap();
            let draining_after_active = sched.list_draining_nodes().await.unwrap();
            assert!(!draining_after_active.contains_key("ghost-node"));

            // 4. deregister_node atomically drops draining marker when unreferenced.
            sched.deregister_node("n0").await.unwrap();
            assert!(!sched.list_draining_nodes().await.unwrap().contains_key("n0"));
            assert!(sched.live_nodes().await.unwrap().is_empty());

            // 5. publish_receipt / get_receipt roundtrip uses single TTL key.
            let receipt = CommandReceipt {
                command_id: "cmd-1".into(),
                node_id: "n0".into(),
                epoch: lease.epoch,
                ok: true,
                error: None,
                pid: Some(42),
            };
            sched.publish_receipt(&receipt).await.unwrap();
            assert_eq!(sched.get_receipt("cmd-1").await.unwrap(), Some(receipt));
            assert_eq!(sched.get_receipt("cmd-missing").await.unwrap(), None);
        });
    }
}
