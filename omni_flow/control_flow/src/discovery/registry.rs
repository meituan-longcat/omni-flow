//! Redis registry with independent heartbeat and cache-refresh workers.
use super::balance::{
    build_default_strategy, BalanceFuture, BalanceSelectionRequest, LoadBalanceSpec,
    LoadBalanceStrategy, LoadBalanceStrategyFactory, RouteAddress, RouteCommitAction,
    RouteDecisionCommit, StrategyBuildContext,
};
use super::codec::{decode_element, encode_element, ListElement, ListValueType};
use super::redis_pool::{scan, RedisPool};
use super::utils::{resolve_route_key, role_replicas_hash, RoleMeta, RoleRouteCandidate};
use super::{DiscoveryError, Result};
use crate::protocol::ids::RequestKey;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn watchdog_monotonic_ms() -> u64 {
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

const RETAIN_CANCEL_ROUTE: &str = r#"
redis.call('HSET', KEYS[1], ARGV[1], ARGV[2])
if redis.call('PTTL', KEYS[1]) < tonumber(ARGV[3]) * 1000 then
    redis.call('EXPIRE', KEYS[1], ARGV[3])
end
return redis.call('GET', KEYS[2])
"#;

const REGISTER_AND_RETAIN_CANCEL_ROUTE: &str = r#"
redis.call('HSET', KEYS[1], ARGV[1], ARGV[2])
redis.call('EXPIRE', KEYS[1], ARGV[3])
redis.call('HSET', KEYS[2], ARGV[1], ARGV[2])
if redis.call('PTTL', KEYS[2]) < tonumber(ARGV[3]) * 1000 then
    redis.call('EXPIRE', KEYS[2], ARGV[3])
end
return redis.call('GET', KEYS[3])
"#;

// Batch registration is followed by one MGET in the same transaction. It must
// not perform the scalar tombstone GET hidden inside the single-route script.
const CANCEL_CHECKS_PUBLISH_AND_MGET: &str = r#"
local n = tonumber(ARGV[1])
local ttl = tonumber(ARGV[2])
local ttl_ms = ttl * 1000
local arg_idx = 3
local pub_key_idx = n + 1
for i = 1, n do
    local has_pub = ARGV[arg_idx]
    arg_idx = arg_idx + 1
    if has_pub == '1' then
        local gc_key = KEYS[pub_key_idx]
        local res_key = KEYS[pub_key_idx + 1]
        pub_key_idx = pub_key_idx + 2
        local member = ARGV[arg_idx]
        local endpoint = ARGV[arg_idx + 1]
        arg_idx = arg_idx + 2
        redis.call('HSET', gc_key, member, endpoint)
        redis.call('EXPIRE', gc_key, ttl)
        redis.call('HSET', res_key, member, endpoint)
        if redis.call('PTTL', res_key) < ttl_ms then
            redis.call('EXPIRE', res_key, ttl)
        end
    end
end
return redis.call('MGET', unpack(KEYS, 1, n))
"#;

pub type RoleInventory = IndexMap<String, IndexMap<String, RoleMeta>>;
pub type RouteRequests = IndexMap<String, IndexMap<String, (LoadBalanceSpec, i64)>>;
pub type RoutePaths = IndexMap<String, IndexMap<String, Vec<RouteAddress>>>;
pub type RouteCandidates = IndexMap<String, IndexMap<String, Vec<RoleRouteCandidate>>>;

#[derive(Clone, Debug, Default, Deserialize)]
struct CacheAffinityHintRow {
    endpoint: String,
    #[serde(default)]
    matched_tokens: usize,
    #[serde(default)]
    device_tokens: usize,
    #[serde(default)]
    host_tokens: usize,
    #[serde(default)]
    uncached_tokens: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheAffinityQueryOutput {
    pub by_role: std::collections::BTreeMap<
        String,
        Vec<omni_flow_data_flow_v2::global_param::metadata::redis::RoleAffinityHit>,
    >,
    /// Chained `page_id` of the first complete fine page (`page_ids[0]`) when
    /// `sequence_hash_ids.len() >= page_tokens`, reused for zero-RTT
    /// deterministic sub-macro Rendezvous affinity without re-hashing tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_page_id: Option<u64>,
}

/// Optional per-request prefix/sub-macro affinity inputs carried into
/// `evaluate_role_route_with_affinity_async` and `evaluate_role_group_route_with_affinity_async`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RouteAffinityContext {
    /// Explicit system-prompt hash (`sys_prompt_hash`) for Control Flow
    /// `PrefixAffinityCache` lookup & recording.
    pub system_prompt_hash: Option<String>,
    /// Deterministic 64-bit sub-macro routing seed (typically `first_page_id`,
    /// falling back to hashed `system_prompt_hash` or `session_id`) used for
    /// zero-RTT cross-Entry Rendezvous (HRW) affinity when macro hits and
    /// explicit prefix scores are empty.
    pub prefix_route_key: Option<u64>,
}

pub fn compute_sub_macro_rendezvous_scores(
    role: &str,
    seed: u64,
    candidates: &[RoleRouteCandidate],
) -> Vec<f64> {
    use blake2::{
        digest::{Update, VariableOutput},
        Blake2bVar,
    };
    let mut ranked: Vec<(usize, u64)> = Vec::with_capacity(candidates.len());
    for (idx, candidate) in candidates.iter().enumerate() {
        let mut hasher = Blake2bVar::new(8).expect("valid 8-byte blake2b output");
        hasher.update(b"omni-flow/sub-macro-hrw/v1\0");
        hasher.update(role.as_bytes());
        hasher.update(b"\0");
        hasher.update(&seed.to_le_bytes());
        hasher.update(candidate.instance_id.as_bytes());
        hasher.update(b"\0");
        hasher.update(&candidate.dp_idx.to_le_bytes());
        let mut digest = [0u8; 8];
        hasher
            .finalize_variable(&mut digest)
            .expect("blake2b finalize");
        ranked.push((idx, u64::from_le_bytes(digest)));
    }
    ranked.sort_by(|&(idx_a, hash_a), &(idx_b, hash_b)| {
        hash_b
            .cmp(&hash_a)
            .then_with(|| candidates[idx_a].instance_id.cmp(&candidates[idx_b].instance_id))
            .then_with(|| candidates[idx_a].dp_idx.cmp(&candidates[idx_b].dp_idx))
    });
    let mut scores = vec![0.0f64; candidates.len()];
    for (rank, (idx, _)) in ranked.into_iter().enumerate() {
        scores[idx] = 1.0 / ((rank + 1) as f64);
    }
    scores
}

/// Compute a deterministic 64-bit routing seed from arbitrary text (e.g.
/// `system_prompt_hash` or `session_id`) when a prompt has `< page_tokens`.
pub fn deterministic_route_seed_from_str(tag: &str, value: &str) -> u64 {
    use blake2::{
        digest::{Update, VariableOutput},
        Blake2bVar,
    };
    let mut hasher = Blake2bVar::new(8).expect("valid 8-byte blake2b output");
    hasher.update(b"omni-flow/route-seed/v1\0");
    hasher.update(tag.as_bytes());
    hasher.update(b"\0");
    hasher.update(value.as_bytes());
    let mut digest = [0u8; 8];
    hasher
        .finalize_variable(&mut digest)
        .expect("blake2b finalize");
    u64::from_le_bytes(digest)
}

/// Result of downstream route selection with optional deferred commit handle.
/// When selected with `save_decision = true`, `pending_commit` is `None` (already persisted).
/// When selected with `save_decision = false`, `pending_commit` holds the composable
/// `RouteDecisionCommit` whose `commit_async()` / `commit()` persists all strategy state.
#[derive(Clone, Debug)]
pub struct RouteSelection {
    pub paths: RoutePaths,
    pub candidates: RouteCandidates,
    pub pending_commit: Option<RouteDecisionCommit>,
}

impl RouteSelection {
    pub fn is_committed(&self) -> bool {
        self.pending_commit
            .as_ref()
            .is_none_or(RouteDecisionCommit::is_committed)
    }

    pub async fn commit_async(&self) -> Result<()> {
        if let Some(handle) = &self.pending_commit {
            handle.commit_async().await?;
        }
        Ok(())
    }

    pub fn commit(&self) -> Result<()> {
        if let Some(handle) = &self.pending_commit {
            handle.commit()?;
        }
        Ok(())
    }

    pub async fn commit_strategy_only_async(&self) -> Result<()> {
        if let Some(handle) = &self.pending_commit {
            handle.commit_strategy_only_async().await?;
        }
        Ok(())
    }

    pub fn commit_strategy_only(&self) -> Result<()> {
        if let Some(handle) = &self.pending_commit {
            handle.commit_strategy_only()?;
        }
        Ok(())
    }
}

/// Structured result of evaluating a target role's own declared `_interface_loadbalance`
/// policy against its live replica/DP load snapshot and cache affinity hits.
/// Used by any upstream router (including derived Entry secondary-dispatch policies)
/// without duplicating policy logic or breaking role-owned load balancing.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RoleRouteEvaluation {
    pub role: String,
    pub interface: String,
    pub selected: RoleRouteCandidate,
    pub policy_name: Option<String>,
    pub matched_tokens: usize,
    pub device_tokens: usize,
    pub host_tokens: usize,
    pub uncached_tokens: usize,
    pub hit_ratio: f64,
    pub running_requests: usize,
    pub queued_requests: usize,
    pub max_running_requests: i64,
    pub busy_ratio: f64,
    #[serde(default)]
    pub waiting_downstream: usize,
    #[serde(default)]
    pub self_busy_ratio: f64,
    #[serde(skip)]
    pub pending_commit: Option<RouteDecisionCommit>,
}

impl PartialEq for RoleRouteEvaluation {
    fn eq(&self, other: &Self) -> bool {
        self.role == other.role
            && self.interface == other.interface
            && self.selected == other.selected
            && self.policy_name == other.policy_name
            && self.matched_tokens == other.matched_tokens
            && self.device_tokens == other.device_tokens
            && self.host_tokens == other.host_tokens
            && self.uncached_tokens == other.uncached_tokens
            && self.hit_ratio == other.hit_ratio
            && self.running_requests == other.running_requests
            && self.queued_requests == other.queued_requests
            && self.max_running_requests == other.max_running_requests
            && self.busy_ratio == other.busy_ratio
            && self.waiting_downstream == other.waiting_downstream
            && self.self_busy_ratio == other.self_busy_ratio
    }
}

impl RoleRouteEvaluation {
    pub fn effective_self_busy_ratio(&self) -> f64 {
        if self.waiting_downstream == 0 {
            self.busy_ratio
        } else {
            self.self_busy_ratio
        }
    }

    pub fn is_committed(&self) -> bool {
        self.pending_commit
            .as_ref()
            .is_none_or(RouteDecisionCommit::is_committed)
    }

    pub async fn commit_async(&self) -> Result<()> {
        if let Some(handle) = &self.pending_commit {
            handle.commit_async().await?;
        }
        Ok(())
    }

    pub fn commit(&self) -> Result<()> {
        if let Some(handle) = &self.pending_commit {
            handle.commit()?;
        }
        Ok(())
    }

    pub async fn commit_strategy_only_async(&self) -> Result<()> {
        if let Some(handle) = &self.pending_commit {
            handle.commit_strategy_only_async().await?;
        }
        Ok(())
    }

    pub fn commit_strategy_only(&self) -> Result<()> {
        if let Some(handle) = &self.pending_commit {
            handle.commit_strategy_only()?;
        }
        Ok(())
    }
}

/// Joint evaluation result across a set of roles participating in the same
/// `GlobalParameters` execution chain (e.g. primary producer + downstream
/// consumer). Each role is evaluated with its own declared `_interface_loadbalance`
/// policy, live DP load, and cache affinity hits, carrying upstream co-location
/// along the chain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoleGroupRouteEvaluation {
    pub parameter: String,
    pub roles: Vec<RoleRouteEvaluation>,
}

impl RoleGroupRouteEvaluation {
    pub fn primary(&self) -> Option<&RoleRouteEvaluation> {
        self.roles.first()
    }

    pub fn by_role(&self, role: &str) -> Option<&RoleRouteEvaluation> {
        self.roles.iter().find(|entry| entry.role == role)
    }

    pub fn is_committed(&self) -> bool {
        self.roles.iter().all(RoleRouteEvaluation::is_committed)
    }

    pub async fn commit_async(&self) -> Result<()> {
        for eval in &self.roles {
            eval.commit_async().await?;
        }
        Ok(())
    }

    pub fn commit(&self) -> Result<()> {
        for eval in &self.roles {
            eval.commit()?;
        }
        Ok(())
    }

    pub fn commit_handle(&self) -> RouteDecisionCommit {
        RouteDecisionCommit::combine(
            self.roles
                .iter()
                .filter_map(|eval| eval.pending_commit.clone()),
        )
    }
}

fn extract_cache_affinity_hints_object(
    request_meta: Option<&Value>,
) -> Option<serde_json::Map<String, Value>> {
    let meta = request_meta?;
    for container in [meta.get("inputs").and_then(Value::as_object), meta.as_object()]
        .into_iter()
        .flatten()
    {
        let Some(raw) = container.get("cache_affinity_hints") else {
            continue;
        };
        match raw {
            Value::Object(obj) => return Some(obj.clone()),
            Value::String(text) => {
                if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(text) {
                    return Some(obj);
                }
            }
            _ => continue,
        }
    }
    None
}

pub fn extract_pinned_targets_map(
    request_meta: Option<&Value>,
) -> Option<BTreeMap<String, (String, String, i64)>> {
    let hints = extract_cache_affinity_hints_object(request_meta)?;
    let pinned = hints.get("pinned_targets").and_then(Value::as_object)?;
    let mut map = BTreeMap::new();
    for (role, entry) in pinned {
        let Some(obj) = entry.as_object() else {
            continue;
        };
        let Some(instance_id) = obj.get("instance_id").and_then(Value::as_str) else {
            continue;
        };
        if instance_id.is_empty() {
            continue;
        }
        let boot_id = obj.get("boot_id").and_then(Value::as_str).unwrap_or("").to_owned();
        let dp_idx = obj.get("dp_idx").and_then(Value::as_i64).unwrap_or(0);
        map.insert(role.clone(), (instance_id.to_owned(), boot_id, dp_idx));
    }
    (!map.is_empty()).then_some(map)
}

/// One explicit subscription peer entry declared by an ingress/routing node
/// (e.g. Entry) inside `parameter_subscriptions[parameter][target_role]`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParameterSubscriptionTarget {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instance_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boot_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ip: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub port: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dp_idx: Option<i64>,
    /// Optional placement override ("highest" or "below_l1"); defaults from direction
    /// (`downstream`/`peers` -> "highest", `upstream` -> "below_l1").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement: Option<String>,
}

/// Explicit per-role directional subscription specification for a `GlobalParameters`
/// instance on a specific request. Declares exactly who is upstream (`reverse`),
/// who is downstream (`forward`), and who is a symmetric peer (`peer`) for the
/// target role, with optional pinned physical instance identity.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExplicitRoleSubscriptions {
    #[serde(default)]
    pub upstream: Vec<ParameterSubscriptionTarget>,
    #[serde(default)]
    pub downstream: Vec<ParameterSubscriptionTarget>,
    #[serde(default)]
    pub peers: Vec<ParameterSubscriptionTarget>,
}

fn parse_subscription_target_list(raw: Option<&Value>) -> Vec<ParameterSubscriptionTarget> {
    let Some(items) = raw.and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            Value::String(role) if !role.is_empty() => {
                out.push(ParameterSubscriptionTarget {
                    role: role.clone(),
                    instance_id: None,
                    boot_id: None,
                    ip: None,
                    port: None,
                    dp_idx: None,
                    placement: None,
                });
            }
            Value::Object(obj) => {
                let Some(role) = obj.get("role").and_then(Value::as_str).filter(|s| !s.is_empty())
                else {
                    continue;
                };
                let instance_id = obj
                    .get("instance_id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
                let boot_id = obj
                    .get("boot_id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
                let ip = obj
                    .get("ip")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
                let port = obj.get("port").and_then(Value::as_i64);
                let dp_idx = obj.get("dp_idx").and_then(Value::as_i64);
                let placement = obj
                    .get("placement")
                    .or_else(|| obj.get("preload_placement"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
                out.push(ParameterSubscriptionTarget {
                    role: role.to_owned(),
                    instance_id,
                    boot_id,
                    ip,
                    port,
                    dp_idx,
                    placement,
                });
            }
            _ => {}
        }
    }
    out
}

/// Extract explicit per-role `{ upstream, downstream, peers }` subscriptions for
/// `(parameter, target_role)` from request payload/hints (top-level
/// `parameter_subscriptions` or `cache_affinity_hints.parameter_subscriptions`).
pub fn extract_explicit_role_subscriptions(
    request_meta: Option<&Value>,
    parameter: &str,
    target_role: &str,
) -> Option<ExplicitRoleSubscriptions> {
    let meta = request_meta?;
    let param_suffix = parameter
        .rsplit_once(':')
        .map(|(_, s)| s)
        .unwrap_or(parameter);
    for container in [meta.get("inputs").and_then(Value::as_object), meta.as_object()]
        .into_iter()
        .flatten()
    {
        let mut candidate_maps: Vec<&serde_json::Map<String, Value>> = Vec::new();
        let parsed_hints_owned;
        if let Some(direct) = container.get("parameter_subscriptions").and_then(Value::as_object) {
            candidate_maps.push(direct);
        }
        if let Some(raw_hints) = container.get("cache_affinity_hints") {
            let hints_obj = match raw_hints {
                Value::Object(obj) => Some(obj),
                Value::String(text) => {
                    parsed_hints_owned = serde_json::from_str::<Value>(text).ok();
                    parsed_hints_owned.as_ref().and_then(Value::as_object)
                }
                _ => None,
            };
            if let Some(sub_map) = hints_obj
                .and_then(|h| h.get("parameter_subscriptions"))
                .and_then(Value::as_object)
            {
                candidate_maps.push(sub_map);
            }
        }
        for sub_map in candidate_maps {
            let Some(param_entry) = sub_map
                .get(parameter)
                .or_else(|| sub_map.get(param_suffix))
                .or_else(|| sub_map.get("*"))
                .and_then(Value::as_object)
            else {
                continue;
            };
            let Some(role_entry) = param_entry.get(target_role).and_then(Value::as_object) else {
                continue;
            };
            return Some(ExplicitRoleSubscriptions {
                upstream: parse_subscription_target_list(role_entry.get("upstream")),
                downstream: parse_subscription_target_list(role_entry.get("downstream")),
                peers: parse_subscription_target_list(role_entry.get("peers")),
            });
        }
    }
    None
}

/// Extract optional active role roster for a given `GlobalParameters` name from
/// `cache_affinity_hints.active_parameter_roles`. When present on a branched
/// graph (e.g. primary vs secondary producer sharing the same `GlobalParameters`),
/// this restricts pub/sub subscriber resolution to only the roles actually
/// participating in this request's chosen branch.
pub fn extract_active_parameter_roles(
    request_meta: Option<&Value>,
    parameter: &str,
) -> Option<BTreeSet<String>> {
    let hints = extract_cache_affinity_hints_object(request_meta)?;
    let active_map = hints.get("active_parameter_roles").and_then(Value::as_object)?;
    let roles_val = active_map
        .get(parameter)
        .or_else(|| {
            let suffix = parameter.rsplit_once(':').map(|(_, s)| s).unwrap_or(parameter);
            active_map.get(suffix)
        })
        .or_else(|| active_map.get("*"))?;
    let list = roles_val.as_array()?;
    let set: BTreeSet<String> = list
        .iter()
        .filter_map(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    (!set.is_empty()).then_some(set)
}

fn extract_pinned_target_for_role(
    request_meta: Option<&Value>,
    role: &str,
) -> Option<(String, String, i64, bool, bool)> {
    let hints = extract_cache_affinity_hints_object(request_meta)?;
    let pinned = hints.get("pinned_targets").and_then(Value::as_object)?;
    let entry = pinned.get(role).and_then(Value::as_object)?;
    let instance_id = entry.get("instance_id").and_then(Value::as_str)?.to_owned();
    if instance_id.is_empty() {
        return None;
    }
    let boot_id = entry.get("boot_id").and_then(Value::as_str).unwrap_or("").to_owned();
    let dp_idx = entry.get("dp_idx").and_then(Value::as_i64).unwrap_or(0);
    let eval_noted = entry.get("eval_noted").and_then(Value::as_bool).unwrap_or(false);
    let eval_committed = entry
        .get("eval_committed")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    Some((instance_id, boot_id, dp_idx, eval_noted, eval_committed))
}

fn select_valid_pinned_candidate(
    snapshot: &super::policy::LoadBalanceMeta,
    request_meta: Option<&Value>,
    role: &str,
) -> Option<usize> {
    let (pin_inst, pin_boot, pin_dp, eval_noted, _) =
        extract_pinned_target_for_role(request_meta, role)?;
    let strict_pin = extract_cache_affinity_hints_object(request_meta)
        .and_then(|hints| {
            hints
                .get("pinned_targets")
                .and_then(Value::as_object)
                .and_then(|pinned| pinned.get(role))
                .and_then(Value::as_object)
                .and_then(|entry| entry.get("strict"))
                .and_then(Value::as_bool)
        })
        .unwrap_or(false);
    let index = snapshot.candidates.iter().position(|c| {
        c.target.instance_id == pin_inst
            && c.target.dp_idx == pin_dp
            && (pin_boot.is_empty() || c.target.boot_id == pin_boot)
    })?;
    if strict_pin {
        return Some(index);
    }
    let cand = &snapshot.candidates[index];
    let rep = snapshot.report(cand);
    let kv_busy = super::policy::kv_utilization(cand, snapshot);
    let still_ok = rep.is_none_or(|r| {
        let pending = if eval_noted {
            cand.pending_dispatches.saturating_sub(1)
        } else {
            cand.pending_dispatches
        };
        let dp_run = r
            .dp
            .get(&cand.target.dp_idx.to_string())
            .map_or(0, |dp| dp.running_requests)
            .saturating_add(pending);
        let run = if r.dp.len() > 1 {
            r.running_requests.saturating_add(pending).max(dp_run)
        } else {
            dp_run
        };
        let req_ok = r.max_running_requests <= 0
            || ((run.saturating_add(r.queued_requests)) as f64 / (r.max_running_requests as f64))
                <= snapshot.cache_max_busy_ratio;
        req_ok && kv_busy <= snapshot.cache_max_busy_ratio.min(0.95)
    });
    still_ok.then_some(index)
}

fn extract_cache_affinity_hints_for_role(
    request_meta: Option<&Value>,
    role: &str,
) -> Option<Vec<CacheAffinityHintRow>> {
    let hints = extract_cache_affinity_hints_object(request_meta)?;
    let by_role = hints.get("by_role").and_then(Value::as_object)?;
    let rows = by_role.get(role).and_then(Value::as_array)?;
    let parsed: Vec<CacheAffinityHintRow> = rows
        .iter()
        .filter_map(|v| serde_json::from_value(v.clone()).ok())
        .collect();
    Some(parsed)
}

fn extract_upstream_host_ip(request_meta: Option<&Value>) -> Option<String> {
    let meta = request_meta?;
    for container in [meta.get("inputs").and_then(Value::as_object), meta.as_object()]
        .into_iter()
        .flatten()
    {
        if let Some(ip) = container
            .get("upstream_prefill_host")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            return Some(ip.to_owned());
        }
    }
    None
}

fn match_replica_cache_hit<'a>(
    replica: &RoleMeta,
    hits: &'a [CacheAffinityHintRow],
) -> Option<&'a CacheAffinityHintRow> {
    let mm_eps = replica.mm_endpoints();
    let has_mm_ep = !mm_eps.is_empty();
    hits.iter().find(|hit| {
        mm_eps.iter().any(|ep| ep == &hit.endpoint)
            || hit.endpoint == replica.instance_id
            || hit.endpoint == replica.ip
            || hit
                .endpoint
                .rsplit_once(':')
                .is_some_and(|(host, _)| host == replica.ip && !has_mm_ep)
    })
}
fn scheduling_config_key_for(inner: &Inner) -> String {
    let deployment_id = inner
        .config
        .cluster_id
        .clone()
        .or_else(|| std::env::var("OMNI_DEPLOYMENT_ID").ok());
    inner
        .key_space
        .scheduling_config(deployment_id.as_deref())
}
// Legacy Redis keys concatenate session and graph IDs with ':'. Sessions
// sharing the first component may therefore alias a graph key (a:b/c vs a/b:c).
// Keep that physical key domain ordered until the wire key schema is migrated.
fn cancel_ordering_key(session: &str) -> &str {
    session.split_once(':').map_or(session, |(prefix,_)|prefix)
}
fn timestamp() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}
fn env_i64(name: &str, default: i64) -> Result<i64> {
    match std::env::var(name) {
        Ok(value) => value
            .parse()
            .map_err(|_| DiscoveryError::Invalid(format!("invalid {name}: {value:?}"))),
        Err(_) => Ok(default),
    }
}
fn env_f64(name: &str, default: f64) -> Result<f64> {
    match std::env::var(name) {
        Ok(value) => value
            .parse()
            .map_err(|_| DiscoveryError::Invalid(format!("invalid {name}: {value:?}"))),
        Err(_) => Ok(default),
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RegistryConfig {
    #[serde(default)]
    pub deployment:Option<super::deployment::Registration>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_version: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_id: Option<String>,
    pub role_name: String,
    pub ip: String,
    pub port: i64,
    pub dp_size: i64,
    pub node_world_size: i64,
    pub node_rank: i64,
    pub redis_url: String,
    pub heartbeat_interval: f64,
    pub query_interval: f64,
    pub ipc_path: Option<String>,
    pub memory_manager_port: Option<i64>,
    pub memory_manager_ipc_path: Option<String>,
    pub register_all_index: bool,
    pub boot_id: String,
    #[serde(default)]
    pub scheduling: super::load::SchedulingConfig,
}
impl RegistryConfig {
    pub fn new(
        role: impl Into<String>,
        ip: impl Into<String>,
        port: i64,
        dp_size: i64,
        redis_url: impl Into<String>,
    ) -> Self {
        Self {
            deployment:None,
            service_version: None,
            cluster_id: None,
            role_name: role.into(),
            ip: ip.into(),
            port,
            dp_size,
            node_world_size: 1,
            node_rank: 0,
            redis_url: redis_url.into(),
            heartbeat_interval: 0.02,
            query_interval: -1.0,
            ipc_path: None,
            memory_manager_port: None,
            memory_manager_ipc_path: None,
            register_all_index: false,
            boot_id: String::new(),
            scheduling: Default::default(),
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct StrategyKey {
    role: String,
    interface: String,
    spec: LoadBalanceSpec,
}
pub type LoadProvider = Arc<dyn Fn() -> std::pin::Pin<Box<dyn std::future::Future<Output=Result<super::load::LoadReport>> + Send>> + Send + Sync>;
struct StrategyState {
    strategy: Arc<dyn LoadBalanceStrategy>,
    topology: omni_native_runtime::io::StateMutex<String>,
}

struct DispatchLoadCommitAction {
    registry: ServiceRegistry,
    targets: Vec<(RoleRouteCandidate, usize)>,
}

impl RouteCommitAction for DispatchLoadCommitAction {
    fn kind(&self) -> &'static str {
        "dispatch_load"
    }
    fn is_dispatch_load(&self) -> bool {
        true
    }

    fn commit_async(&self) -> BalanceFuture<'_, ()> {
        Box::pin(async move {
            if !self.registry.scheduling_config_arc().enabled {
                return Ok(());
            }
            let mut estimates = self
                .registry
                .inner
                .dispatch_load
                .lock()
                .map_err(|_| DiscoveryError::Poisoned)?;
            for (target, uncached_tokens) in &self.targets {
                estimates.note_dispatch_with_uncached(
                    &target.instance_id,
                    &target.boot_id,
                    target.dp_idx,
                    *uncached_tokens,
                );
            }
            Ok(())
        })
    }
}

struct PrefixAffinityCommitAction {
    registry: ServiceRegistry,
    role: String,
    sys_prompt_hash: String,
    target: RoleRouteCandidate,
}

impl RouteCommitAction for PrefixAffinityCommitAction {
    fn kind(&self) -> &'static str {
        "prefix_affinity"
    }

    fn commit_async(&self) -> BalanceFuture<'_, ()> {
        Box::pin(async move {
            let scheduling = self.registry.scheduling_config_arc();
            self.registry.inner.prefix_affinity.record_async_in(
                &self.registry.inner.pool,
                &self.registry.inner.key_space,
                &scheduling.prefix_affinity,
                &self.role,
                &self.sys_prompt_hash,
                &self.target,
            );
            Ok(())
        })
    }
}

struct FencedStrategyCommitAction {
    selection: Arc<RoutingCoordination>,
    strategy_interface: String,
    key_value: Option<String>,
    inner: Arc<dyn RouteCommitAction>,
}

impl RouteCommitAction for FencedStrategyCommitAction {
    fn kind(&self) -> &'static str {
        self.inner.kind()
    }
    fn is_dispatch_load(&self) -> bool {
        self.inner.is_dispatch_load()
    }

    fn commit_async(&self) -> BalanceFuture<'_, ()> {
        Box::pin(async move {
            let _topology = self.selection.topology.read().await;
            let affinity_gate = match &self.key_value {
                Some(value) => Some(self.selection.affinity_gate(&self.strategy_interface, value)?),
                None => None,
            };
            let _affinity = match &affinity_gate {
                Some(gate) => Some(gate.lock_async().await),
                None => None,
            };
            self.inner.commit_async().await
        })
    }
}
#[derive(Default)]
struct AffinityGates {
    gates: HashMap<(String, String), std::sync::Weak<omni_native_runtime::io::StateMutex<()>>>,
    visits: usize,
}
#[derive(Default)]
struct RoutingCoordination {
    topology: omni_native_runtime::io::AsyncRwLock<()>,
    selection: omni_native_runtime::io::StateMutex<()>,
    affinity: Mutex<AffinityGates>,
}
impl RoutingCoordination {
    fn affinity_gate(&self, namespace: &str, value: &str) -> Result<Arc<omni_native_runtime::io::StateMutex<()>>> {
        let mut cache = self.affinity.lock().map_err(|_| DiscoveryError::Poisoned)?;
        // Weak entries retain no owners. Amortize cleanup across lookups even
        // when the number of live affinities remains above the sweep interval.
        cache.visits += 1;
        if cache.visits == 1024 {
            cache.gates.retain(|_, gate| gate.strong_count() != 0);
            cache.visits = 0;
        }
        let gates = &mut cache.gates;
        let key = (namespace.into(), value.into());
        if let Some(gate) = gates.get(&key).and_then(std::sync::Weak::upgrade) { return Ok(gate); }
        let gate = Arc::new(omni_native_runtime::io::StateMutex::new(()));
        gates.insert(key, Arc::downgrade(&gate));
        Ok(gate)
    }
}
// Advisory prediction only. The owned routing task retains this guard through
// assignment's physical completion; failure/drop releases only its own token.
struct DispatchPrediction {
    inner: Arc<Inner>,
    token: Option<super::load::DispatchReservation>,
}
impl DispatchPrediction {
    fn commit(mut self, target: &RoleRouteCandidate) -> Result<()> {
        let mut estimates = self.inner.dispatch_load.lock().map_err(|_| DiscoveryError::Poisoned)?;
        if !estimates.commit(self.token.take().unwrap(), &target.instance_id, &target.boot_id, target.dp_idx) {
            return Err(DiscoveryError::Invalid("dispatch prediction owner mismatch".into()));
        }
        Ok(())
    }
}
impl Drop for DispatchPrediction {
    fn drop(&mut self) {
        if let Some(token) = self.token.take() {
            self.inner.dispatch_load.lock().unwrap_or_else(std::sync::PoisonError::into_inner).release(token);
        }
    }
}
#[derive(Default)]
struct CancelMgetCoalescer {
    in_flight: bool,
    pending: Vec<(Vec<String>, crate::support::promise::Resolver<Result<Vec<bool>>>)>,
}

#[derive(Default)]
struct RegisterGraphCoalescer {
    in_flight: bool,
    pending: Vec<(
        String,
        String,
        String,
        String,
        String,
        String,
        crate::support::promise::Resolver<Result<()>>,
    )>,
}

#[derive(Default)]
struct RemoveGraphCoalescer {
    in_flight: bool,
    pending: Vec<(
        String,
        String,
        String,
        crate::support::promise::Resolver<Result<()>>,
    )>,
}

struct ReadinessFlight {
    outcome: omni_native_runtime::io::StateMutex<
        Option<std::result::Result<super::deployment::Observation, String>>,
    >,
}

struct Inner {
    cancel_commands: Arc<omni_native_runtime::io::ordered::KeyedOrderedLanes>,
    cancel_mget: Mutex<CancelMgetCoalescer>,
    register_graph_batch: Mutex<RegisterGraphCoalescer>,
    remove_graph_batch: Mutex<RemoveGraphCoalescer>,
    config: RegistryConfig,
    key_space: super::version::KeySpace,
    scheduling: RwLock<Arc<super::load::SchedulingConfig>>,
    scheduling_raw: Mutex<Option<String>>,
    load_provider: RwLock<Option<LoadProvider>>,
    load_metrics: RwLock<BTreeMap<String, f64>>,
    interface_load_metrics: RwLock<BTreeMap<String, BTreeMap<String, f64>>>,
    interface_metric_windows: Mutex<BTreeMap<String, BTreeMap<String, super::metrics::WindowedMetricSeries>>>,
    interface_metric_services: RwLock<BTreeMap<String, Arc<omni_native_runtime::service_abi::NativeService>>>,
    dispatch_load: Mutex<super::load::DispatchLoad>,
    prefix_affinity: super::prefix_affinity::PrefixAffinityCache,
    selection: Mutex<HashMap<String,Arc<RoutingCoordination>>>,
    pool: Arc<RedisPool>,
    current: Mutex<RoleMeta>,
    role_key_ttl: i64,
    healthy_timeout: f64,
    cache: RwLock<RoleInventory>,
    cache_warmed: AtomicBool,
    readiness:Mutex<HashMap<String,(u64,super::deployment::Observation)>>,
    readiness_flights: Mutex<HashMap<(u64, String), Arc<ReadinessFlight>>>,
    strategies: Mutex<HashMap<StrategyKey, Arc<StrategyState>>>,
    strategy_factories: RwLock<HashMap<String, LoadBalanceStrategyFactory>>,
    last_background_error: Mutex<Option<String>>,
    cache_metadata: Mutex<HashMap<String, Arc<omni_flow_data_flow_v2::global_param::metadata::redis::RedisMetadata>>>,
    watchdog_timeout_ms: AtomicU64,
    watchdog_last_touch_ms: AtomicU64,
}
impl Inner {
    fn is_watchdog_expired(&self) -> bool {
        let timeout_ms = self.watchdog_timeout_ms.load(Ordering::Acquire);
        if timeout_ms == 0 {
            return false;
        }
        let last_ms = self.watchdog_last_touch_ms.load(Ordering::Acquire);
        watchdog_monotonic_ms().saturating_sub(last_ms) > timeout_ms
    }
    fn effective_status(&self, raw_status: &str) -> String {
        if raw_status == "healthy" && self.is_watchdog_expired() {
            "unhealthy".to_string()
        } else {
            raw_status.to_string()
        }
    }
}
#[derive(Default)]
struct Wake {
    stop: Mutex<bool>,
    condition: Condvar,
}
impl Wake {
    fn wait(&self, duration: Duration) -> bool {
        let stop = self
            .stop
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (stop, _) = self
            .condition
            .wait_timeout_while(stop, duration, |stop| !*stop)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *stop
    }
    fn stop(&self) {
        *self
            .stop
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = true;
        self.condition.notify_all();
    }
}
#[derive(Default)]
struct Lifecycle {
    wake: Option<Arc<Wake>>,
    heartbeat: Option<JoinHandle<()>>,
    query: Option<JoinHandle<()>>,
    load_stop: Option<tokio_util::sync::CancellationToken>,
    load_done: Option<omni_native_runtime::promise::Promise<()>>,
}
impl Drop for Lifecycle {
    fn drop(&mut self) {
        // Arc runs this once for the last registry owner. A strong_count check
        // in each ServiceRegistry::drop races concurrent final clone drops and
        // can leave both workers retaining Inner forever.
        if let Some(wake) = self.wake.take() {
            wake.stop();
        }
        if let Some(stop) = self.load_stop.take() {
            stop.cancel();
        }
        for worker in [self.heartbeat.take(), self.query.take()]
            .into_iter()
            .flatten()
        {
            let _ = worker.join();
        }
        if let Some(done) = self.load_done.take() {
            let _ = omni_native_runtime::task::block_on(done);
        }
    }
}
#[derive(Clone)]
pub struct ServiceRegistry {
    inner: Arc<Inner>,
    lifecycle: Arc<Mutex<Lifecycle>>,
}
impl ServiceRegistry {
    pub fn new(mut config: RegistryConfig) -> Result<Self> {
        if config.deployment.is_none() {
            config.deployment=super::deployment::from_env()?;
        }
        if let Some(registration)=&config.deployment {registration.validate(&config.ip)?;}
        let key_space = match config.service_version {
            Some(ver) => super::version::KeySpace::for_version(Some(ver))?,
            None => super::version::KeySpace::from_env()?,
        };
        config.service_version = key_space.service_version();
        if config.cluster_id.is_none() {
            config.cluster_id = super::version::cluster_id_from_env();
        }

        if !config.heartbeat_interval.is_finite() || !config.query_interval.is_finite() {
            return Err(DiscoveryError::Invalid(
                "registry intervals must be finite".into(),
            ));
        }
        let pool = RedisPool::new(
            &config.redis_url,
            env_i64("OMNI_ROLE_REDIS_MAX_CONNECTIONS", crate::hyperparams::discovery::REDIS_DEFAULT_MAX_CONNECTIONS)?.max(4) as usize,
        )?;
        let default_ttl_floor = if pool.is_sentinel() {
            crate::hyperparams::discovery::SENTINEL_ROLE_KEY_TTL_FLOOR_S
        } else {
            crate::hyperparams::discovery::ROLE_KEY_TTL_FLOOR_S
        };
        let default_healthy_floor = if pool.is_sentinel() {
            crate::hyperparams::discovery::SENTINEL_ROLE_HEALTHY_TIMEOUT_FLOOR_S
        } else {
            crate::hyperparams::discovery::ROLE_HEALTHY_TIMEOUT_FLOOR_S
        };
        let role_key_ttl = ((config.heartbeat_interval * 8.0) as i64)
            .max(env_i64("OMNI_ROLE_KEY_TTL_FLOOR", default_ttl_floor)?.max(2));
        let healthy_timeout = (config.heartbeat_interval * 4.0)
            .max(role_key_ttl as f64 / 2.0)
            .max(env_f64("OMNI_ROLE_HEALTHY_TIMEOUT_FLOOR", default_healthy_floor)?)
            .max(crate::hyperparams::discovery::ROLE_HEALTHY_TIMEOUT_FLOOR_S);
        config.scheduling.validate()?;
        let initial_scheduling = Arc::new(config.scheduling.clone());
        let current = RoleMeta {
            deployment:config.deployment.as_ref().map(|r|r.reference()),
            service_version: config.service_version,
            load_policy:None,
            name: config.role_name.clone(),
            ip: config.ip.clone(),
            port: config.port,
            instance_id: format!("{}:{}", config.ip, config.port),
            dp_size: config.dp_size,
            node_world_size: config.node_world_size,
            node_rank: config.node_rank,
            status: "healthy".into(),
            ipc_path: config.ipc_path.clone(),
            heartbeat_ts: None,
            boot_id: config.boot_id.clone(),
            load: None,
            memory_manager:if config.memory_manager_port.is_some() || config.memory_manager_ipc_path.is_some() {
                Some(super::utils::MemoryManagerAddress {ip:config.ip.clone(),port:config.memory_manager_port,ipc_path:config.memory_manager_ipc_path.clone(),peer_endpoints:Vec::new()})
            }else{None},
        };
        Ok(Self {
            inner: Arc::new(Inner {
                cancel_commands: omni_native_runtime::io::ordered::KeyedOrderedLanes::new(
                    crate::hyperparams::discovery::CANCEL_COMMAND_LANE_CAPACITY,
                )
                    .map_err(|e| DiscoveryError::Invalid(e.to_string()))?,
                cancel_mget: Mutex::new(CancelMgetCoalescer::default()),
                register_graph_batch: Mutex::new(RegisterGraphCoalescer::default()),
                remove_graph_batch: Mutex::new(RemoveGraphCoalescer::default()),
                config,
                key_space,
                scheduling: RwLock::new(initial_scheduling),
                scheduling_raw: Mutex::new(None),
                pool,
                current: Mutex::new(current),
                load_provider: RwLock::new(None),
                load_metrics: RwLock::new(BTreeMap::new()),
                interface_load_metrics: RwLock::new(BTreeMap::new()),
                interface_metric_windows: Mutex::new(BTreeMap::new()),
                interface_metric_services: RwLock::new(BTreeMap::new()),
                dispatch_load: Mutex::new(Default::default()),
                prefix_affinity: super::prefix_affinity::PrefixAffinityCache::default(),
                selection: Mutex::new(HashMap::new()),
                role_key_ttl,
                healthy_timeout,
                cache: RwLock::new(IndexMap::new()),
                cache_warmed: AtomicBool::new(false),
                readiness:Mutex::new(HashMap::new()),
                readiness_flights: Mutex::new(HashMap::new()),
                strategies: Mutex::new(HashMap::new()),
                strategy_factories: RwLock::new(HashMap::new()),
                last_background_error: Mutex::new(None),
                cache_metadata: Mutex::new(HashMap::new()),
                watchdog_timeout_ms: AtomicU64::new(0),
                watchdog_last_touch_ms: AtomicU64::new(watchdog_monotonic_ms()),
            }),
            lifecycle: Arc::new(Mutex::new(Lifecycle::default())),
        })
    }
    pub fn set_load_policy(&self,policy:Option<String>)->Result<()> {
        super::policy::resolve(policy.as_deref())?;
        self.inner.current.lock().map_err(|_|DiscoveryError::Poisoned)?.load_policy=policy;
        Ok(())
    }
    pub fn set_load_provider(&self, provider: LoadProvider) {
        let old=self.inner.load_provider.write().unwrap().replace(provider);
        drop(old);
    }
    pub fn update_load_metrics(&self, metrics: BTreeMap<String, f64>) {
        let mut guard = self.inner.load_metrics.write().unwrap();
        for (key, value) in metrics {
            if !key.is_empty() && value.is_finite() {
                guard.insert(key, value);
            }
        }
    }
    pub fn clear_load_metrics(&self) {
        self.inner.load_metrics.write().unwrap().clear();
    }
    pub fn load_metrics_snapshot(&self) -> BTreeMap<String, f64> {
        self.inner.load_metrics.read().unwrap().clone()
    }
    pub fn update_interface_load_metrics(&self, interface: &str, metrics: BTreeMap<String, f64>) {
        let iface = interface.trim();
        if iface.is_empty() {
            return;
        }
        let mut guard = self.inner.interface_load_metrics.write().unwrap();
        let entry = guard.entry(iface.to_owned()).or_default();
        for (key, value) in metrics {
            if !key.is_empty() && value.is_finite() {
                entry.insert(key, value);
            }
        }
    }
    pub fn clear_interface_load_metrics(&self, interface: Option<&str>) {
        let mut guard = self.inner.interface_load_metrics.write().unwrap();
        if let Some(iface) = interface {
            guard.remove(iface.trim());
        } else {
            guard.clear();
        }
    }
    pub fn interface_load_metrics_snapshot(&self) -> BTreeMap<String, BTreeMap<String, f64>> {
        self.inner.interface_load_metrics.read().unwrap().clone()
    }
    pub fn record_interface_metrics(&self, interface: &str, metrics: BTreeMap<String, f64>) {
        let iface = interface.trim();
        if iface.is_empty() || metrics.is_empty() {
            return;
        }
        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let mut guard = self.inner.interface_metric_windows.lock().unwrap();
        let bucket = guard.entry(iface.to_owned()).or_default();
        for (key, value) in metrics {
            if !key.is_empty() && value.is_finite() {
                bucket.entry(key).or_default().record(value, now_secs);
            }
        }
    }
    pub fn interface_digests_snapshot(
        &self,
    ) -> BTreeMap<String, BTreeMap<String, super::metrics::MetricDigest>> {
        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let guard = self.inner.interface_metric_windows.lock().unwrap();
        let mut out = BTreeMap::new();
        for (iface, series_map) in guard.iter() {
            let mut iface_digests = BTreeMap::new();
            for (metric, series) in series_map {
                if let Some(digest) = series.snapshot(now_secs) {
                    iface_digests.insert(metric.clone(), digest);
                }
            }
            if !iface_digests.is_empty() {
                out.insert(iface.clone(), iface_digests);
            }
        }
        out
    }
    pub async fn collect_interface_digests_async(
        &self,
    ) -> BTreeMap<String, BTreeMap<String, super::metrics::MetricDigest>> {
        self.collect_interface_telemetry_async().await.1
    }
    pub async fn collect_interface_telemetry_async(
        &self,
    ) -> (
        BTreeMap<String, BTreeMap<String, f64>>,
        BTreeMap<String, BTreeMap<String, super::metrics::MetricDigest>>,
    ) {
        let mut metrics = self.interface_load_metrics_snapshot();
        let mut digests = self.interface_digests_snapshot();
        let round2 = |val: f64| (val * 100.0).round() / 100.0;
        let services: Vec<(String, Arc<omni_native_runtime::service_abi::NativeService>)> = self
            .inner
            .interface_metric_services
            .read()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        for (iface, service) in services {
            let Ok(Some(Ok(bytes))) =
                tokio::time::timeout(Duration::from_millis(50), service.call(b"digests")).await
            else {
                continue;
            };
            let Ok(reply) = serde_json::from_slice::<Value>(&bytes) else {
                continue;
            };
            let payload = reply.get("data").unwrap_or(&reply);
            if let Ok(parsed) = serde_json::from_value::<BTreeMap<String, super::metrics::MetricDigest>>(
                payload.clone(),
            ) {
                if !parsed.is_empty() {
                    let metric_bucket = metrics.entry(iface.clone()).or_default();
                    for (key, digest) in &parsed {
                        if !key.is_empty() && digest.n > 0 && digest.sum.is_finite() {
                            metric_bucket.insert(key.clone(), round2(digest.sum / (digest.n as f64)));
                        }
                    }
                    digests.entry(iface).or_default().extend(parsed);
                }
            }
        }
        (metrics, digests)
    }
    pub fn register_interface_metrics_service(
        &self,
        interface: &str,
        service: Arc<omni_native_runtime::service_abi::NativeService>,
    ) {
        let iface = interface.trim();
        if iface.is_empty() {
            return;
        }
        self.inner
            .interface_metric_services
            .write()
            .unwrap()
            .insert(iface.to_owned(), service);
    }
    pub async fn collect_interface_metrics_async(&self) -> BTreeMap<String, BTreeMap<String, f64>> {
        self.collect_interface_telemetry_async().await.0
    }
    pub fn publish_load_report(&self, report: super::load::LoadReport) -> Result<()> {
        report.validate(self.inner.config.dp_size)?;
        self.inner
            .current
            .lock()
            .map_err(|_| DiscoveryError::Poisoned)?
            .load = Some(report);
        self.heartbeat()
    }
    /// Register a custom/derived `LoadBalanceStrategy` factory for `LoadBalanceSpec::Custom { name, .. }`.
    pub fn register_load_balance_strategy(
        &self,
        name: impl Into<String>,
        factory: LoadBalanceStrategyFactory,
    ) -> Result<()> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(DiscoveryError::Invalid(
                "load balance strategy name must not be empty".into(),
            ));
        }
        self.inner
            .strategy_factories
            .write()
            .map_err(|_| DiscoveryError::Poisoned)?
            .insert(name, factory);
        Ok(())
    }
    fn get_or_create_strategy_state(
        &self,
        role: &str,
        strategy_interface: &str,
        spec: &LoadBalanceSpec,
    ) -> Result<Arc<StrategyState>> {
        let key = StrategyKey {
            role: role.to_owned(),
            interface: strategy_interface.to_owned(),
            spec: spec.clone(),
        };
        {
            let strategies = self
                .inner
                .strategies
                .lock()
                .map_err(|_| DiscoveryError::Poisoned)?;
            if let Some(existing) = strategies.get(&key) {
                return Ok(existing.clone());
            }
        }
        let default_ttl = self.scheduling_config_arc().session_ttl_seconds;
        let ctx = StrategyBuildContext {
            spec,
            role,
            interface: strategy_interface,
            pool: self.inner.pool.clone(),
            key_space: self.inner.key_space,
            default_session_ttl_seconds: default_ttl,
        };
        let created_strategy = {
            let factories = self
                .inner
                .strategy_factories
                .read()
                .map_err(|_| DiscoveryError::Poisoned)?;
            build_default_strategy(&ctx, &factories)?
        };
        let mut strategies = self
            .inner
            .strategies
            .lock()
            .map_err(|_| DiscoveryError::Poisoned)?;
        Ok(strategies
            .entry(key)
            .or_insert_with(|| {
                Arc::new(StrategyState {
                    strategy: created_strategy,
                    topology: omni_native_runtime::io::StateMutex::new(String::new()),
                })
            })
            .clone())
    }
    pub fn config(&self) -> &RegistryConfig {
        &self.inner.config
    }
    pub fn scheduling_config_arc(&self) -> Arc<super::load::SchedulingConfig> {
        self.inner
            .scheduling
            .read()
            .map(|guard| Arc::clone(&*guard))
            .unwrap_or_else(|_| Arc::new(self.inner.config.scheduling.clone()))
    }
    pub fn scheduling_config(&self) -> super::load::SchedulingConfig {
        (*self.scheduling_config_arc()).clone()
    }
    pub async fn update_scheduling_config_async(
        &self,
        next: super::load::SchedulingConfig,
    ) -> Result<super::load::SchedulingConfig> {
        next.validate()?;
        let encoded = serde_json::to_string(&next)
            .map_err(|e| DiscoveryError::Invalid(e.to_string()))?;
        let key = scheduling_config_key_for(&self.inner);
        let mut pipe = redis::pipe();
        pipe.cmd("SET")
            .arg(&key)
            .arg(&encoded)
            .ignore()
            .cmd("INCR")
            .arg(self.inner.key_space.topology_rev())
            .ignore();
        let _: () = self.inner.pool.query_pipeline(pipe).await?;
        if let Ok(mut guard) = self.inner.scheduling.write() {
            *guard = Arc::new(next.clone());
        }
        if let Ok(mut raw_guard) = self.inner.scheduling_raw.lock() {
            *raw_guard = Some(encoded);
        }
        Ok(next)
    }
    pub async fn refresh_scheduling_config_async(&self) -> Result<super::load::SchedulingConfig> {
        let key = scheduling_config_key_for(&self.inner);
        let mut cmd = redis::cmd("GET");
        cmd.arg(&key);
        let raw: Option<String> = self.inner.pool.query_command(cmd).await?;
        if let Some(text) = raw {
            let unchanged = self
                .inner
                .scheduling_raw
                .lock()
                .ok()
                .is_some_and(|prev| prev.as_deref() == Some(text.as_str()));
            if !unchanged {
                if let Ok(parsed) = serde_json::from_str::<super::load::SchedulingConfig>(&text) {
                    if parsed.validate().is_ok() {
                        if let Ok(mut guard) = self.inner.scheduling.write() {
                            *guard = Arc::new(parsed.clone());
                        }
                        if let Ok(mut raw_guard) = self.inner.scheduling_raw.lock() {
                            *raw_guard = Some(text);
                        }
                        return Ok(parsed);
                    }
                }
            }
        }
        Ok(self.scheduling_config())
    }
    pub fn is_running(&self) -> bool {
        self.lifecycle.lock().unwrap().wake.is_some()
    }
    pub fn redis_pool_capacity(&self) -> usize {
        self.inner.pool.capacity()
    }
    pub fn current_role_meta(&self) -> Result<RoleMeta> {
        Ok(self
            .inner
            .current
            .lock()
            .map_err(|_| DiscoveryError::Poisoned)?
            .clone())
    }
    pub fn set_status(&self, status: impl Into<String>) -> Result<()> {
        self.inner
            .current
            .lock()
            .map_err(|_| DiscoveryError::Poisoned)?
            .status = status.into();
        Ok(())
    }
    pub fn compare_and_set_status(
        &self,
        expected: &str,
        new_status: impl Into<String>,
    ) -> Result<bool> {
        let mut current = self
            .inner
            .current
            .lock()
            .map_err(|_| DiscoveryError::Poisoned)?;
        if current.status == expected {
            current.status = new_status.into();
            Ok(true)
        } else {
            Ok(false)
        }
    }
    pub fn enable_liveness_watchdog(&self, timeout_s: f64) -> Result<()> {
        if !timeout_s.is_finite() || timeout_s <= 0.0 {
            return Err(DiscoveryError::Invalid(
                "liveness watchdog timeout must be positive and finite".into(),
            ));
        }
        let timeout_ms = (timeout_s * 1000.0).ceil().clamp(1.0, u64::MAX as f64) as u64;
        self.inner
            .watchdog_last_touch_ms
            .store(watchdog_monotonic_ms(), Ordering::Release);
        self.inner
            .watchdog_timeout_ms
            .store(timeout_ms, Ordering::Release);
        Ok(())
    }
    pub fn disable_liveness_watchdog(&self) {
        self.inner.watchdog_timeout_ms.store(0, Ordering::Release);
    }
    pub fn touch_liveness(&self) {
        self.inner
            .watchdog_last_touch_ms
            .store(watchdog_monotonic_ms(), Ordering::Release);
    }
    pub fn is_liveness_watchdog_expired(&self) -> bool {
        self.inner.is_watchdog_expired()
    }
    pub fn set_dp_size(&self, size: i64) -> Result<()> {
        self.inner
            .current
            .lock()
            .map_err(|_| DiscoveryError::Poisoned)?
            .dp_size = size;
        Ok(())
    }
    pub(crate) async fn publish_draining_async(
        &self,
        expected: &super::resource_plan::InstanceVersion,
    ) -> Result<()> {
        {
            let mut current = self
                .inner
                .current
                .lock()
                .map_err(|_| DiscoveryError::Poisoned)?;
            if current.instance_id != expected.instance_id
                || current.boot_id != expected.boot_id
                || !matches!(current.status.as_str(), "healthy" | "draining")
            {
                return Err(DiscoveryError::Invalid(
                    "drain target changed incarnation or lifecycle".into(),
                ));
            }
            current.status = "draining".into();
        }
        let config = &self.inner.config;
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| {
            redis::Script::new(
                r#"
if redis.call('HGET',KEYS[1],'instance_id')~=ARGV[1] or redis.call('HGET',KEYS[1],'boot_id')~=ARGV[2] then return 0 end
local status=redis.call('HGET',KEYS[1],'status')
if status~='healthy' and status~='draining' then return 0 end
redis.call('HSET',KEYS[1],'status','draining')
if status~='draining' then redis.call('INCR',KEYS[2]) end
return 1
"#,
            )
        });
        let applied: i64 = self
            .inner
            .pool
            .invoke_script(
                script,
                vec![
                    self.inner.key_space.role_key(&config.role_name, &config.ip, config.port),
                    self.inner.key_space.topology_rev(),
                ],
                vec![expected.instance_id.clone(), expected.boot_id.clone()],
            )
            .await?;
        if applied != 1 {
            return Err(DiscoveryError::Invalid(
                "drain discovery incarnation/status changed".into(),
            ));
        }
        Ok(())
    }
    pub async fn publish_healthy_async(
        &self,
        expected: &super::resource_plan::InstanceVersion,
    ) -> Result<()> {
        {
            let mut current = self
                .inner
                .current
                .lock()
                .map_err(|_| DiscoveryError::Poisoned)?;
            if current.instance_id != expected.instance_id
                || current.boot_id != expected.boot_id
                || !matches!(current.status.as_str(), "draining" | "healthy")
            {
                return Ok(());
            }
            current.status = "healthy".into();
        }
        let config = &self.inner.config;
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| {
            redis::Script::new(
                r#"
if redis.call('HGET',KEYS[1],'instance_id')~=ARGV[1] or redis.call('HGET',KEYS[1],'boot_id')~=ARGV[2] then return 0 end
local status=redis.call('HGET',KEYS[1],'status')
if status~='draining' and status~='healthy' then return 0 end
redis.call('HSET',KEYS[1],'status','healthy')
if status~='healthy' then redis.call('INCR',KEYS[2]) end
return 1
"#,
            )
        });
        let _: i64 = self
            .inner
            .pool
            .invoke_script(
                script,
                vec![
                    self.inner.key_space.role_key(&config.role_name, &config.ip, config.port),
                    self.inner.key_space.topology_rev(),
                ],
                vec![expected.instance_id.clone(), expected.boot_id.clone()],
            )
            .await?;
        Ok(())
    }
    pub fn service_version(&self) -> Option<u64> {
        self.inner.key_space.service_version()
    }
    pub fn key_space(&self) -> super::version::KeySpace {
        self.inner.key_space
    }
    pub fn cluster_id(&self) -> Option<&str> {
        self.inner.config.cluster_id.as_deref()
    }
    pub fn version_registry(
        &self,
        cluster_id: impl Into<String>,
    ) -> Result<super::version::VersionRegistry> {
        super::version::VersionRegistry::from_pool(self.inner.pool.clone(), cluster_id)
    }
    pub async fn evaluate_version_readiness_async(
        &self,
    ) -> Result<Option<super::version::VersionReadiness>> {
        let Some(ver) = self.inner.key_space.service_version() else {
            return Ok(None);
        };
        let cluster_id = self.resolve_cluster_namespace_async().await;
        let registry = self.version_registry(cluster_id)?;
        match registry
            .evaluate_readiness_async(ver, self.inner.healthy_timeout)
            .await
        {
            Ok(readiness) => Ok(Some(readiness)),
            Err(err) if err.to_string().contains("version not found") => Ok(None),
            Err(err) => Err(err),
        }
    }
    pub fn evaluate_version_readiness(&self) -> Result<Option<super::version::VersionReadiness>> {
        omni_native_runtime::task::block_on(self.evaluate_version_readiness_async())
    }
    pub fn resource_operations(
        &self,
        scope: super::resource_operations::ResourceScope,
    ) -> Result<super::resource_operations::ResourceOperations> {
        super::resource_operations::ResourceOperations::new_in(
            self.inner.pool.clone(),
            self.inner.key_space,
            scope,
        )
    }
    pub fn resource_operations_for_version(
        &self,
        service_version: Option<u64>,
        scope: super::resource_operations::ResourceScope,
    ) -> Result<super::resource_operations::ResourceOperations> {
        let key_space = super::version::KeySpace::for_version(service_version)?;
        super::resource_operations::ResourceOperations::new_in(
            self.inner.pool.clone(),
            key_space,
            scope,
        )
    }
    pub fn cluster_scheduler(
        &self,
        namespace: impl Into<String>,
    ) -> Result<super::cluster_scheduler::ClusterScheduler> {
        super::cluster_scheduler::ClusterScheduler::from_pool(self.inner.pool.clone(), namespace)
    }
    pub async fn resolve_cluster_namespace_async(&self) -> String {
        if let Some(cid) = self
            .inner
            .config
            .cluster_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return cid.to_owned();
        }
        if let Some(cid) = super::version::cluster_id_from_env() {
            return cid;
        }
        if let Ok(mut keys) = self.inner.pool.scan_async("omni:cluster:*", 200).await {
            keys.sort();
            for suffix in [":versions:records", ":nodes", ":allocation_policy"] {
                for key in &keys {
                    if let Some(mid) = key
                        .strip_prefix("omni:cluster:")
                        .and_then(|s| s.strip_suffix(suffix))
                    {
                        if !mid.is_empty() {
                            return mid.to_owned();
                        }
                    }
                }
            }
        }
        "default".to_owned()
    }
    pub fn list_resource_scopes_async(
        &self,
    ) -> impl std::future::Future<Output = Result<Vec<super::resource_operations::ResourceScope>>> + '_ {
        self.list_resource_scopes_for_version_async(self.inner.key_space.service_version())
    }
    pub fn list_resource_scopes_for_version_async(
        &self,
        service_version: Option<u64>,
    ) -> impl std::future::Future<Output = Result<Vec<super::resource_operations::ResourceScope>>> + '_ {
        async move {
            let key_space = super::version::KeySpace::for_version(service_version)?;
            let pattern = key_space.resource_operations_pattern();
            let prefix = key_space.resource_operations_prefix();
            let keys: Vec<String> = self
                .inner
                .pool
                .scan_async(&pattern, 200)
                .await?;
            let mut seen = BTreeSet::new();
            let mut scopes = Vec::new();
            for key in keys {
                if let Some(raw) = key.strip_prefix(&prefix) {
                    if let Ok(scope) =
                        serde_json::from_str::<super::resource_operations::ResourceScope>(raw)
                    {
                        if seen.insert((scope.deployment_id.clone(), scope.resource_group.clone())) {
                            scopes.push(scope);
                        }
                    }
                }
            }
            scopes.sort_by(|a, b| {
                (&a.deployment_id, &a.resource_group).cmp(&(&b.deployment_id, &b.resource_group))
            });
            Ok(scopes)
        }
    }
    pub fn role_key_ttl(&self) -> i64 {
        self.inner.role_key_ttl
    }
    pub fn healthy_timeout(&self) -> f64 {
        self.inner.healthy_timeout
    }
    pub fn last_background_error(&self) -> Option<String> {
        self.inner
            .last_background_error
            .lock()
            .ok()
            .and_then(|error| error.clone())
    }

    /// Aggregate `mm_endpoint -> Vec<role>` for all healthy live replicas
    /// belonging to `target_roles` from the local discovery cache. One MM daemon
    /// hosting multiple roles naturally maps to a `Vec<String>` of all hosted roles.
    pub fn endpoint_roles_for(&self, target_roles: &[String]) -> Result<std::collections::BTreeMap<String, Vec<String>>> {
        let inventory = self.inner.cache.read().map_err(|_| DiscoveryError::Poisoned)?;
        let now = timestamp();
        let mut map: std::collections::BTreeMap<String, Vec<String>> = std::collections::BTreeMap::new();
        for role in target_roles {
            let Some(replicas) = inventory.get(role) else {
                continue;
            };
            for meta in replicas.values() {
                if meta.dp_size <= 0
                    || meta.status != "healthy"
                    || !meta.heartbeat_ts.is_some_and(|stamp| {
                        stamp.is_finite() && (stamp - now).abs() <= self.inner.healthy_timeout
                    })
                    || !meta.is_healthy(now, self.inner.healthy_timeout)
                {
                    continue;
                }
                let endpoint = meta
                    .memory_manager
                    .as_ref()
                    .and_then(|mm| mm.port.map(|port| format!("{}:{port}", mm.ip)))
                    .unwrap_or_else(|| meta.instance_id.clone());
                let entry = map.entry(endpoint).or_default();
                if !entry.contains(role) {
                    entry.push(role.clone());
                }
            }
        }
        Ok(map)
    }

    async fn routable_endpoint_roles_and_aliases_for(
        &self,
        target_roles: &[String],
    ) -> Result<(
        std::collections::BTreeMap<String, Vec<String>>,
        std::collections::BTreeMap<String, String>,
    )> {
        let snapshots: Vec<(String, IndexMap<String, RoleMeta>)> = {
            let inventory = self.inner.cache.read().map_err(|_| DiscoveryError::Poisoned)?;
            target_roles
                .iter()
                .map(|role| (role.clone(), inventory.get(role).cloned().unwrap_or_default()))
                .collect()
        };
        let mut map: std::collections::BTreeMap<String, Vec<String>> = std::collections::BTreeMap::new();
        let mut aliases: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
        let now = timestamp();
        for (role, mut replicas) in snapshots {
            if replicas.is_empty() && self.inner.config.query_interval <= 0.0 {
                if let Ok(loaded) = self.load_role_async(&role, true).await {
                    replicas = loaded;
                }
            }
            if replicas.is_empty() {
                continue;
            }
            let filtered = match self.filter_dispatch_candidates(replicas.clone()).await {
                Ok(valid) => valid,
                Err(_) => {
                    replicas.retain(|_, meta| {
                        meta.dp_size > 0
                            && meta.status == "healthy"
                            && meta.is_healthy(now, self.inner.healthy_timeout)
                    });
                    replicas
                }
            };
            for meta in filtered.values() {
                let eps = meta.mm_endpoints();
                let canonical = eps
                    .first()
                    .cloned()
                    .unwrap_or_else(|| meta.instance_id.clone());
                let entry = map.entry(canonical.clone()).or_default();
                if !entry.contains(&role) {
                    entry.push(role.clone());
                }
                for peer_ep in eps.into_iter().skip(1) {
                    aliases.entry(peer_ep).or_insert_with(|| canonical.clone());
                }
            }
        }
        Ok((map, aliases))
    }

    /// Look up existing live session-routed affinity endpoints (`omni:lb:sess:<role>::<sid>`
    /// for canonical `SessionLoadBalance` and `omni:lb:sess:<role>:<iface>:<sid>` fallback)
    /// for `target_roles` and map each matched routable replica back to its Data Flow MM
    /// endpoint so macro-page cache-aware routing can combine Redis macro-page hits
    /// with `min(macro_page_tokens, input_len)` local sub-macro hit credit.
    async fn session_affinity_endpoints_for(
        &self,
        target_roles: &[String],
        routable_endpoints: &std::collections::BTreeMap<String, Vec<String>>,
        session_id: &str,
        role_interfaces: Option<&BTreeMap<String, String>>,
        role_load_balances: Option<&BTreeMap<String, LoadBalanceSpec>>,
        default_session_ttl: u64,
    ) -> (std::collections::BTreeMap<String, String>, std::collections::BTreeMap<String, usize>) {
        let mut resolved = std::collections::BTreeMap::new();
        let mut observed_tokens = std::collections::BTreeMap::new();
        if session_id.is_empty()
            || target_roles.is_empty()
            || routable_endpoints.is_empty()
            || self.inner.config.redis_url.is_empty()
        {
            return (resolved, observed_tokens);
        }
        let mut live_by_role: std::collections::BTreeMap<String, Vec<(String, i64, String, String)>> =
            std::collections::BTreeMap::new();
        {
            let Ok(inventory) = self.inner.cache.read() else {
                return (resolved, observed_tokens);
            };
            let now = timestamp();
            for role in target_roles {
                // Skip roles whose LoadBalance is stateless (`session_ttl_seconds == 0`
                // or non-keyed) so we never pay a guaranteed-empty Redis `HMGET` RTT.
                if let Some(lb) = role_load_balances.and_then(|m| m.get(role)) {
                    let ttl = lb.session_ttl_seconds().unwrap_or(default_session_ttl);
                    if !lb.is_keyed() || ttl == 0 {
                        continue;
                    }
                } else if default_session_ttl == 0 {
                    continue;
                }
                let Some(replicas) = inventory.get(role) else {
                    continue;
                };
                let mut rows = Vec::new();
                for meta in replicas.values() {
                    if !meta.is_healthy(now, self.inner.healthy_timeout) {
                        continue;
                    }
                    let endpoint = meta
                        .memory_manager
                        .as_ref()
                        .and_then(|mm| mm.port.map(|port| format!("{}:{port}", mm.ip)))
                        .unwrap_or_else(|| meta.instance_id.clone());
                    if !routable_endpoints
                        .get(&endpoint)
                        .is_some_and(|roles| roles.iter().any(|r| r == role))
                    {
                        continue;
                    }
                    rows.push((meta.ip.clone(), meta.port, meta.boot_id.clone(), endpoint));
                }
                if !rows.is_empty() {
                    live_by_role.insert(role.clone(), rows);
                }
            }
        }
        if live_by_role.is_empty() {
            return (resolved, observed_tokens);
        }
        let ordered_roles: Vec<String> = live_by_role.keys().cloned().collect();
        let mut probe_keys: Vec<(String, String)> = Vec::with_capacity(ordered_roles.len() * 2);
        let mut pipeline = redis::pipe();
        for role in &ordered_roles {
            let canonical_key = self.inner.key_space.session_lb_key(role, "", session_id);
            pipeline
                .cmd("HMGET")
                .arg(&canonical_key)
                .arg(&["dest_ip", "dest_port", "dest_boot_id", "last_prompt_tokens"]);
            probe_keys.push((role.clone(), canonical_key));
            let iface = role_interfaces
                .and_then(|map| map.get(role))
                .map(String::as_str)
                .unwrap_or("generate");
            if !iface.is_empty() {
                let iface_key = self.inner.key_space.session_lb_key(role, iface, session_id);
                pipeline
                    .cmd("HMGET")
                    .arg(&iface_key)
                    .arg(&["dest_ip", "dest_port", "dest_boot_id", "last_prompt_tokens"]);
                probe_keys.push((role.clone(), iface_key));
            }
        }
        let Ok(rows) = self
            .inner
            .pool
            .query_pipeline::<Vec<Vec<Option<String>>>>(pipeline)
            .await
        else {
            return (resolved, observed_tokens);
        };
        for ((role, _), vals) in probe_keys.into_iter().zip(rows) {
            if resolved.contains_key(&role) {
                continue;
            }
            let Some(dest_ip) = vals.first().and_then(Clone::clone) else {
                continue;
            };
            let Ok(dest_port) = vals
                .get(1)
                .and_then(Option::as_deref)
                .unwrap_or("")
                .parse::<i64>()
            else {
                continue;
            };
            let dest_boot = vals.get(2).and_then(Option::as_deref).unwrap_or("");
            let last_tokens = vals
                .get(3)
                .and_then(Option::as_deref)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0);
            if let Some(replicas) = live_by_role.get(&role) {
                if let Some((_, _, _, mm_ep)) = replicas.iter().find(|(ip, port, boot, _)| {
                    *ip == dest_ip && *port == dest_port && (dest_boot.is_empty() || boot == dest_boot)
                }) {
                    if last_tokens > 0 {
                        observed_tokens.insert(role.clone(), last_tokens);
                    }
                    resolved.insert(role, mm_ep.clone());
                }
            }
        }
        (resolved, observed_tokens)
    }

    /// Native async read-only Data Flow Top-K cache affinity query grouped by role.
    /// Supports configurable logical macro-page probing (`macro_page_tokens`, e.g.
    /// 8192 = 64/128 fine pages -> boundary fine `page_id[(m+1)*K - 1]`) and optional
    /// co-configured session routing (`session_id` -> `min(macro_page_tokens, input_len)`
    /// hit credit for sub-macro local residency).
    #[allow(clippy::too_many_arguments)]
    pub async fn query_cache_affinity_async(
        &self,
        namespace: &str,
        parameter: &str,
        revision: &str,
        schema: &str,
        component: &str,
        sequence_hash_ids: &[i128],
        page_tokens: usize,
        target_roles: &[String],
        top_k: Option<usize>,
        timeout_ms: Option<u64>,
        macro_page_tokens: Option<usize>,
        session_id: Option<&str>,
        session_routing_enabled: bool,
        role_interfaces: Option<&BTreeMap<String, String>>,
    ) -> Result<CacheAffinityQueryOutput> {
        self.query_cache_affinity_with_balances_async(
            namespace,
            parameter,
            revision,
            schema,
            component,
            sequence_hash_ids,
            page_tokens,
            target_roles,
            top_k,
            timeout_ms,
            macro_page_tokens,
            session_id,
            session_routing_enabled,
            role_interfaces,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn query_cache_affinity_with_balances_async(
        &self,
        namespace: &str,
        parameter: &str,
        revision: &str,
        schema: &str,
        component: &str,
        sequence_hash_ids: &[i128],
        page_tokens: usize,
        target_roles: &[String],
        top_k: Option<usize>,
        timeout_ms: Option<u64>,
        macro_page_tokens: Option<usize>,
        session_id: Option<&str>,
        session_routing_enabled: bool,
        role_interfaces: Option<&BTreeMap<String, String>>,
        role_load_balances: Option<&BTreeMap<String, LoadBalanceSpec>>,
    ) -> Result<CacheAffinityQueryOutput> {
        use omni_flow_data_flow_v2::global_param::sequence::content;
        use omni_flow_data_flow_v2::global_param::metadata::redis::{
            PrefixAffinityQuery, RedisMetadata,
        };
        use omni_flow_data_flow_v2::global_param::replicas::PageIdentity;

        let scheduling_snapshot = self.scheduling_config_arc();
        let cfg = &scheduling_snapshot.cache_affinity;
        let (endpoint_roles, endpoint_aliases) = self.routable_endpoint_roles_and_aliases_for(target_roles).await?;
        let mut empty = CacheAffinityQueryOutput {
            by_role: std::collections::BTreeMap::new(),
            first_page_id: None,
        };
        for role in target_roles {
            empty.by_role.entry(role.clone()).or_default();
        }
        if sequence_hash_ids.is_empty() || page_tokens == 0 || endpoint_roles.is_empty() {
            return Ok(empty);
        }
        let page_ids = content::derive_page_ids(sequence_hash_ids, page_tokens, None)
            .map_err(|e| DiscoveryError::Invalid(e.to_string()))?;
        let complete_count = sequence_hash_ids.len() / page_tokens;
        let first_page_id = (complete_count > 0).then(|| page_ids[0]);
        empty.first_page_id = first_page_id;
        // Single authoritative macro-page granularity: when `OMNI_FLOW_REDIS_MACRO_PAGE_TOKENS`
        // is configured (propagated from `resources.redis.macro_page_tokens` to MM and Entry),
        // keep Entry aligned with MM unless an explicit non-zero override matches.
        let env_macro_tokens = std::env::var("OMNI_FLOW_REDIS_MACRO_PAGE_TOKENS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok());
        let resolved_macro_tokens = match macro_page_tokens {
            Some(explicit) => explicit,
            None => {
                if let Some(env_val) = env_macro_tokens {
                    env_val
                } else if cfg.macro_page_tokens > 0 {
                    cfg.macro_page_tokens
                } else {
                    0
                }
            }
        };
        let (pages, probe_step_tokens, assumed_session_tokens) =
            if resolved_macro_tokens > page_tokens && resolved_macro_tokens % page_tokens == 0 {
                let macro_pages = resolved_macro_tokens / page_tokens;
                let complete_macros = complete_count / macro_pages;
                let boundary_pages: Vec<PageIdentity> = (0..complete_macros)
                    .map(|m| {
                        let boundary_idx = (m + 1) * macro_pages - 1;
                        PageIdentity {
                            parameter: parameter.into(),
                            revision: revision.into(),
                            schema: schema.into(),
                            component: component.into(),
                            page_id: page_ids[boundary_idx],
                        }
                    })
                    .collect();
                (boundary_pages, resolved_macro_tokens, resolved_macro_tokens)
            } else {
                let fine_pages: Vec<PageIdentity> = page_ids[..complete_count]
                    .iter()
                    .map(|&page_id| PageIdentity {
                        parameter: parameter.into(),
                        revision: revision.into(),
                        schema: schema.into(),
                        component: component.into(),
                        page_id,
                    })
                    .collect();
                let credit = if resolved_macro_tokens > 0 {
                    resolved_macro_tokens
                } else {
                    page_tokens
                };
                (fine_pages, page_tokens, credit)
            };
        let (session_affinity_endpoints, session_observed_tokens) = if session_routing_enabled {
            if let Some(sid) = session_id.filter(|s| !s.is_empty()) {
                self.session_affinity_endpoints_for(
                    target_roles,
                    &endpoint_roles,
                    sid,
                    role_interfaces,
                    role_load_balances,
                    scheduling_snapshot.session_ttl_seconds,
                )
                    .await
            } else {
                (std::collections::BTreeMap::new(), std::collections::BTreeMap::new())
            }
        } else {
            (std::collections::BTreeMap::new(), std::collections::BTreeMap::new())
        };
        if pages.is_empty() && session_affinity_endpoints.is_empty() {
            return Ok(empty);
        }
        let resolved_timeout = timeout_ms.unwrap_or(cfg.probe_timeout_ms).max(1);
        let metadata = {
            let mut cache = self.inner.cache_metadata.lock().map_err(|_| DiscoveryError::Poisoned)?;
            if let Some(existing) = cache.get(namespace) {
                existing.clone()
            } else {
                match RedisMetadata::open(
                    omni_flow_data_flow_v2::global_param::metadata::redis::MetadataMode::Redis,
                    Some(&self.inner.config.redis_url),
                    namespace,
                    Some(namespace),
                    2,
                    Duration::from_millis(resolved_timeout.max(500)),
                ) {
                    Ok(opened) => {
                        let created = Arc::new(opened);
                        cache.insert(namespace.to_owned(), created.clone());
                        created
                    }
                    Err(_) => return Ok(empty),
                }
            }
        };
        let query = PrefixAffinityQuery {
            pages,
            page_tokens: probe_step_tokens,
            total_tokens: sequence_hash_ids.len(),
            endpoint_roles,
            endpoint_aliases,
            top_k: top_k.unwrap_or(cfg.top_k),
            timeout_ms: resolved_timeout,
            session_affinity_endpoints,
            session_assumed_hit_tokens: if session_routing_enabled { assumed_session_tokens } else { 0 },
            session_observed_tokens,
        };
        let mut result = metadata.query_prefix_affinity(&query).await;
        for role in target_roles {
            result.by_role.entry(role.clone()).or_default();
        }
        Ok(CacheAffinityQueryOutput {
            by_role: result.by_role,
            first_page_id,
        })
    }

    /// Generic Control Flow API: evaluate a target `(role, interface)` using that
    /// role's own declared `_interface_loadbalance` policy, `LoadBalanceSpec` strategy,
    /// live DP load reports, role-specific scheduling overrides, and optional cache affinity hits.
    ///
    /// - Returns `Ok(None)` when no healthy/dispatchable replica is available for `role`
    ///   (callers treat `None` directly as role unavailability without a separate liveness check).
    /// - When `save_decision == true`: persists routing state immediately (Redis session/keyed
    ///   affinity, dispatch load, round-robin cursor, or custom strategy state).
    /// - When `save_decision == false`: performs zero persistent mutations and attaches a
    ///   `RouteDecisionCommit` handle on `RoleRouteEvaluation::pending_commit` whose
    ///   `commit_async()` / `commit()` persists the decision once finalized.
    #[allow(clippy::too_many_arguments)]
    pub async fn evaluate_role_route_async(
        &self,
        role: &str,
        interface: &str,
        load_balance: &LoadBalanceSpec,
        session_id: &str,
        request_key: Option<&RequestKey>,
        total_tokens: usize,
        role_hits: &[omni_flow_data_flow_v2::global_param::metadata::redis::RoleAffinityHit],
        upstream_host_ip: Option<&str>,
        fresh: bool,
        save_decision: bool,
    ) -> Result<Option<RoleRouteEvaluation>> {
        self.evaluate_role_route_with_affinity_async(
            role,
            interface,
            load_balance,
            session_id,
            request_key,
            total_tokens,
            role_hits,
            upstream_host_ip,
            None,
            fresh,
            save_decision,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn evaluate_role_route_with_affinity_async(
        &self,
        role: &str,
        interface: &str,
        load_balance: &LoadBalanceSpec,
        session_id: &str,
        request_key: Option<&RequestKey>,
        total_tokens: usize,
        role_hits: &[omni_flow_data_flow_v2::global_param::metadata::redis::RoleAffinityHit],
        upstream_host_ip: Option<&str>,
        affinity_ctx: Option<&RouteAffinityContext>,
        fresh: bool,
        save_decision: bool,
    ) -> Result<Option<RoleRouteEvaluation>> {
        let cache_warm = self.inner.cache_warmed.load(Ordering::Acquire)
            && self.inner.config.query_interval > 0.0
            && self.is_running();
        let mut replicas = if fresh {
            if self.inner.config.redis_url.is_empty() {
                self.inner
                    .cache
                    .read()
                    .map_err(|_| DiscoveryError::Poisoned)?
                    .get(role)
                    .cloned()
                    .unwrap_or_default()
            } else {
                self.load_role_async(role, true).await?
            }
        } else {
            let cached = {
                let inventory = self.inner.cache.read().map_err(|_| DiscoveryError::Poisoned)?;
                inventory.get(role).cloned().unwrap_or_default()
            };
            if !cached.is_empty() || cache_warm || self.inner.config.redis_url.is_empty() {
                cached
            } else {
                self.load_role_async(role, true).await?
            }
        };
        if replicas.is_empty() {
            return Ok(None);
        }
        let now = timestamp();
        let replicas = match self.filter_dispatch_candidates(replicas.clone()).await {
            Ok(valid) => valid,
            Err(_) => {
                replicas.retain(|_, meta| {
                    meta.dp_size > 0
                        && meta.status == "healthy"
                        && meta.is_healthy(now, self.inner.healthy_timeout)
                });
                replicas
            }
        };
        if replicas.is_empty() {
            return Ok(None);
        }

        let policies: std::collections::BTreeSet<_> =
            replicas.values().map(|meta| meta.load_policy.clone()).collect();
        if policies.len() > 1 {
            return Err(DiscoveryError::Invalid(
                "replicas disagree on _interface_loadbalance".into(),
            ));
        }
        let policy_name = policies.iter().next().and_then(|p| p.as_deref());
        let policy = super::policy::resolve_native(policy_name)
            .or_else(|_| super::policy::resolve(policy_name))?;

        let mut slots = Vec::new();
        for meta in replicas.values() {
            for dp in 0..meta.dp_size {
                slots.push((meta.ip.clone(), meta.port, dp, meta.ipc_path.clone()));
            }
        }
        slots.sort_by(|a, b| (&a.0, a.1, a.2).cmp(&(&b.0, b.1, b.2)));
        if slots.is_empty() {
            return Ok(None);
        }

        let hit_rows: Vec<CacheAffinityHintRow> = role_hits
            .iter()
            .map(|h| CacheAffinityHintRow {
                endpoint: h.endpoint.clone(),
                matched_tokens: h.matched_tokens,
                device_tokens: h.device_tokens,
                host_tokens: h.host_tokens,
                uncached_tokens: h.uncached_tokens,
            })
            .collect();
        let scheduling = self.scheduling_config_arc();
        let (role_balance, role_cache_skew, role_busy_ratio) =
            scheduling.resolve_balance_for_interface(role, interface);
        let max_skew = if !hit_rows.is_empty()
            || scheduling.has_explicit_max_load_skew_for_interface(role, interface)
        {
            role_cache_skew
        } else {
            scheduling.prefix_affinity.max_load_skew
        };

        let affinity_candidates: Vec<RoleRouteCandidate> = slots
            .iter()
            .map(|(ip, port, dp, ipc)| {
                let meta = replicas
                    .values()
                    .find(|m| &m.ip == ip && m.port == *port)
                    .unwrap();
                RoleRouteCandidate {
                    role: role.to_owned(),
                    instance_id: meta.instance_id.clone(),
                    boot_id: meta.boot_id.clone(),
                    ip: ip.clone(),
                    port: *port,
                    dp_idx: *dp,
                    ipc_path: ipc.clone(),
                }
            })
            .collect();

        let is_cache_aware_policy = matches!(
            policy_name,
            Some("load_balance.requests_kv_cache_aware.v1" | "load_balance.requests_kv_prefix.v1")
        );
        let sys_prompt_hash = affinity_ctx
            .and_then(|ctx| ctx.system_prompt_hash.as_deref())
            .filter(|s| !s.is_empty());
        let mut prefix_scores: Option<Vec<f64>> = if is_cache_aware_policy
            && super::prefix_affinity::should_skip(
                &scheduling.prefix_affinity,
                &self.inner.config.redis_url,
                affinity_candidates.len(),
            )
            .is_ok()
        {
            if let Some(hash) = sys_prompt_hash {
                self.inner
                    .prefix_affinity
                    .query_scores_in(
                        &self.inner.pool,
                        &self.inner.key_space,
                        &scheduling.prefix_affinity,
                        role,
                        hash,
                        &affinity_candidates,
                    )
                    .await
            } else {
                None
            }
        } else {
            None
        };
        // Zero-RTT deterministic sub-macro Rendezvous fallback: when Redis
        // macro hits and explicit system-prompt scores are both absent (e.g.
        // prompts `< macro_page_tokens` or stateless `session_ttl_seconds == 0`),
        // score candidates deterministically by `(role, prefix_route_key)` so
        // multi-turn short sessions and shared sub-macro prefixes consistently
        // land on the same warm DP (within `max_load_skew` / `cache_max_busy_ratio`)
        // and immediately hit DP-local fine-page KV cache with zero Redis writes.
        let has_positive_prefix = prefix_scores
            .as_ref()
            .is_some_and(|scores| scores.iter().any(|&v| v > 0.0));
        if is_cache_aware_policy
            && hit_rows.is_empty()
            && !has_positive_prefix
            && !matches!(role_balance.strategy, super::load::AffinityBalanceStrategy::LoadOnly)
            && affinity_candidates.len() > 1
        {
            if let Some(seed) = affinity_ctx.and_then(|ctx| ctx.prefix_route_key) {
                prefix_scores = Some(compute_sub_macro_rendezvous_scores(
                    role,
                    seed,
                    &affinity_candidates,
                ));
            }
        }

        let snapshot = {
            let mut estimates = self
                .inner
                .dispatch_load
                .lock()
                .map_err(|_| DiscoveryError::Poisoned)?;
            let candidates = slots
                .iter()
                .enumerate()
                .map(|(slot_idx, (ip, port, dp, ipc))| {
                    let (instance_index, m) = replicas
                        .values()
                        .enumerate()
                        .find(|(_, m)| &m.ip == ip && m.port == *port)
                        .unwrap();
                    let hit = match_replica_cache_hit(m, &hit_rows);
                    super::policy::CandidateLoad {
                        target: RoleRouteCandidate {
                            role: role.to_owned(),
                            instance_id: m.instance_id.clone(),
                            boot_id: m.boot_id.clone(),
                            ip: ip.clone(),
                            port: *port,
                            dp_idx: *dp,
                            ipc_path: ipc.clone(),
                        },
                        instance_index,
                        pending_dispatches: estimates.pending(
                            &m.instance_id,
                            &m.boot_id,
                            *dp,
                            m.load.as_ref().map_or(0, |r| r.sequence),
                        ),
                        pending_uncached_tokens: estimates.pending_uncached(
                            &m.instance_id,
                            &m.boot_id,
                            *dp,
                            m.load.as_ref().map_or(0, |r| r.sequence),
                        ),
                        prefix_affinity_score: prefix_scores
                            .as_ref()
                            .and_then(|s| s.get(slot_idx))
                            .copied()
                            .unwrap_or(0.0),
                        cache_matched_tokens: hit.map_or(0, |h| h.matched_tokens),
                        cache_device_tokens: hit.map_or(0, |h| h.device_tokens),
                        cache_host_tokens: hit.map_or(0, |h| h.host_tokens),
                        cache_uncached_tokens: hit
                            .map_or(total_tokens, |h| total_tokens.saturating_sub(h.matched_tokens)),
                        co_located_with_upstream: upstream_host_ip == Some(m.ip.as_str()),
                    }
                })
                .collect();
            super::policy::LoadBalanceMeta {
                role: role.to_owned(),
                interface: interface.to_owned(),
                request: request_key.cloned(),
                session_id: session_id.to_owned(),
                instances: replicas.values().cloned().collect(),
                selection_ordinal: 0,
                requested_count: 1,
                candidates,
                now,
                max_age_s: (scheduling.report_interval_ms as f64 / 100.0).max(1.0),
                selection_tick: estimates.tick(),
                prefix_max_load_skew: max_skew,
                cache_max_busy_ratio: role_busy_ratio,
                balance: role_balance,
            }
        };

        let effective_session_ttl = load_balance
            .session_ttl_seconds()
            .unwrap_or(scheduling.session_ttl_seconds);
        let stateless_session = load_balance.is_keyed() && effective_session_ttl == 0;
        let is_stateful_keyed = load_balance.is_keyed() && !stateless_session && !session_id.is_empty();
        let needs_strategy =
            is_stateful_keyed || !scheduling.enabled || load_balance.custom_name().is_some();
        let use_cache_aware_over_pin = matches!(
            policy_name,
            Some("load_balance.requests_kv_cache_aware.v1" | "load_balance.requests_kv_prefix.v1")
        ) && !hit_rows.is_empty();

        let mut pending_actions: Vec<Arc<dyn RouteCommitAction>> = Vec::new();
        let chosen_idx = if needs_strategy {
            let selection = self
                .inner
                .selection
                .lock()
                .map_err(|_| DiscoveryError::Poisoned)?
                .entry(role.to_owned())
                .or_insert_with(|| Arc::new(RoutingCoordination::default()))
                .clone();
            let affinity_namespace = if let Some(key) = load_balance.input_key_name() {
                super::utils::affinity_namespace("input", key)
            } else if let Some(key) = load_balance.route_key().filter(|key| *key != "req.session_id")
            {
                super::utils::affinity_namespace("route", key)
            } else {
                String::new()
            };
            let strategy_interface = if load_balance.is_keyed() {
                affinity_namespace.as_str()
            } else {
                interface
            };
            let state = self.get_or_create_strategy_state(role, strategy_interface, load_balance)?;
            let topology = role_replicas_hash(&replicas);
            let _topology = loop {
                let read = selection.topology.read().await;
                if *state.topology.lock_async().await == topology {
                    break read;
                }
                drop(read);
                let write = selection.topology.write().await;
                let mut previous = state.topology.lock_async().await;
                if *previous != topology {
                    state.strategy.update_role_async(&replicas).await?;
                    *previous = topology.clone();
                }
                drop(previous);
                drop(write);
            };
            let affinity_gate = if load_balance.is_keyed() {
                Some(selection.affinity_gate(strategy_interface, session_id)?)
            } else {
                None
            };
            let _affinity = match &affinity_gate {
                Some(gate) => Some(gate.lock_async().await),
                None => None,
            };
            let current_gc_id = request_key.map(|k| k.gc_id()).filter(|g| !g.is_empty());
            let existing_with_gc = if is_stateful_keyed {
                state
                    .strategy
                    .existing_with_gc_async(session_id, &affinity_candidates, save_decision)
                    .await?
            } else {
                None
            };
            let same_gc_bound = existing_with_gc
                .as_ref()
                .and_then(|(_, bound_gc)| bound_gc.as_deref())
                .is_some_and(|bound_gc| current_gc_id == Some(bound_gc));
            let existing = existing_with_gc.map(|(addr, _)| addr);
            let existing_idx = existing.as_ref().and_then(|existing_addr| {
                snapshot.candidates.iter().position(|c| {
                    c.target.ip == existing_addr.0
                        && c.target.port == existing_addr.1
                        && c.target.dp_idx == existing_addr.2
                })
            });
            let session_overload_migrate = !same_gc_bound
                && load_balance.is_session()
                && scheduling.enabled
                && existing_idx.is_some_and(|idx| {
                    super::policy::session_binding_should_migrate(&snapshot.candidates[idx], &snapshot)
                });
            let override_existing_pin = !same_gc_bound && (use_cache_aware_over_pin || session_overload_migrate);
            if let Some(existing_addr) = existing.filter(|_| !override_existing_pin) {
                let idx = snapshot
                    .candidates
                    .iter()
                    .position(|c| {
                        c.target.ip == existing_addr.0
                            && c.target.port == existing_addr.1
                            && c.target.dp_idx == existing_addr.2
                    })
                    .ok_or_else(|| {
                        DiscoveryError::Invalid("existing affinity returned unknown target".into())
                    })?;
                let chosen_target = snapshot.candidates[idx].target.clone();
                if save_decision {
                    if (!same_gc_bound && current_gc_id.is_some()) || total_tokens > 0 {
                        state
                            .strategy
                            .pin_existing_gc_with_tokens_async(
                                session_id,
                                &affinity_candidates,
                                current_gc_id,
                                total_tokens,
                            )
                            .await?;
                    }
                    let chosen_uncached = snapshot.candidates[idx].cache_uncached_tokens;
                    self.note_evaluated_dispatch_with_uncached(&chosen_target, chosen_uncached);
                } else {
                    let chosen_uncached = snapshot.candidates[idx].cache_uncached_tokens;
                    if let Some(action) = state.strategy.commit_existing_action_with_tokens(
                        session_id,
                        &chosen_target,
                        &affinity_candidates,
                        false,
                        current_gc_id,
                        total_tokens,
                    ) {
                        pending_actions.push(Arc::new(FencedStrategyCommitAction {
                            selection: selection.clone(),
                            strategy_interface: strategy_interface.to_owned(),
                            key_value: load_balance.is_keyed().then(|| session_id.to_owned()),
                            inner: action,
                        }));
                    }
                    if scheduling.enabled {
                        pending_actions.push(Arc::new(DispatchLoadCommitAction {
                            registry: self.clone(),
                            targets: vec![(chosen_target, chosen_uncached)],
                        }));
                    }
                }
                idx
            } else {
                let mut policy_snapshot = snapshot.clone();
                if session_overload_migrate {
                    if let Some(idx) = existing_idx {
                        if policy_snapshot.candidates[idx].prefix_affinity_score <= 0.0 {
                            policy_snapshot.candidates[idx].prefix_affinity_score = 1.0;
                        }
                    }
                }
                let preferred_target = if scheduling.enabled && !matches!(load_balance, LoadBalanceSpec::Broadcast) {
                    let decision = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        policy(&policy_snapshot)
                    }))
                    .map_err(|_| DiscoveryError::Invalid("Rust load balance policy panicked".into()))??;
                    let idx = policy_snapshot.validate_decision(&decision)?;
                    Some(policy_snapshot.candidates[idx].target.clone())
                } else {
                    None
                };
                let outcome = state
                    .strategy
                    .select_async(BalanceSelectionRequest {
                        session_key: session_id,
                        count: 1,
                        preferred: preferred_target.as_ref(),
                        candidates: &affinity_candidates,
                        force_override: override_existing_pin,
                        save_decision,
                        gc_id: current_gc_id,
                        prompt_tokens: total_tokens,
                    })
                    .await?;
                let Some(selected_addrs) = outcome.selected.filter(|items| !items.is_empty()) else {
                    return Ok(None);
                };
                let (ip, port, dp, _) = &selected_addrs[0];
                let idx = snapshot
                    .candidates
                    .iter()
                    .position(|c| &c.target.ip == ip && c.target.port == *port && c.target.dp_idx == *dp)
                    .ok_or_else(|| {
                        DiscoveryError::Invalid("load balance strategy returned unknown target".into())
                    })?;
                let chosen_target = snapshot.candidates[idx].target.clone();
                let chosen_uncached = snapshot.candidates[idx].cache_uncached_tokens;
                if save_decision {
                    self.note_evaluated_dispatch_with_uncached(&chosen_target, chosen_uncached);
                } else {
                    if let Some(action) = outcome.pending_commit {
                        pending_actions.push(Arc::new(FencedStrategyCommitAction {
                            selection: selection.clone(),
                            strategy_interface: strategy_interface.to_owned(),
                            key_value: load_balance.is_keyed().then(|| session_id.to_owned()),
                            inner: action,
                        }));
                    }
                    if scheduling.enabled {
                        pending_actions.push(Arc::new(DispatchLoadCommitAction {
                            registry: self.clone(),
                            targets: vec![(chosen_target, chosen_uncached)],
                        }));
                    }
                }
                idx
            }
        } else {
            let decision =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| policy(&snapshot)))
                    .map_err(|_| DiscoveryError::Invalid("Rust load balance policy panicked".into()))??;
            let idx = snapshot.validate_decision(&decision)?;
            let chosen_target = snapshot.candidates[idx].target.clone();
            let chosen_uncached = snapshot.candidates[idx].cache_uncached_tokens;
            if save_decision {
                self.note_evaluated_dispatch_with_uncached(&chosen_target, chosen_uncached);
            } else if scheduling.enabled {
                pending_actions.push(Arc::new(DispatchLoadCommitAction {
                    registry: self.clone(),
                    targets: vec![(chosen_target, chosen_uncached)],
                }));
            }
            idx
        };

        let chosen = &snapshot.candidates[chosen_idx];
        if let Some(hash) = sys_prompt_hash {
            if is_cache_aware_policy
                && super::prefix_affinity::should_skip(
                    &scheduling.prefix_affinity,
                    &self.inner.config.redis_url,
                    affinity_candidates.len(),
                )
                .is_ok()
            {
                if save_decision {
                    self.inner
                        .prefix_affinity
                        .record_async_in(
                            &self.inner.pool,
                            &self.inner.key_space,
                            &scheduling.prefix_affinity,
                            role,
                            hash,
                            &chosen.target,
                        );
                } else {
                    pending_actions.push(Arc::new(PrefixAffinityCommitAction {
                        registry: self.clone(),
                        role: role.to_owned(),
                        sys_prompt_hash: hash.to_owned(),
                        target: chosen.target.clone(),
                    }));
                }
            }
        }
        let report = snapshot.report(chosen);
        let dp_running = report
            .and_then(|r| r.dp.get(&chosen.target.dp_idx.to_string()))
            .map_or(0, |dp| dp.running_requests)
            .saturating_add(chosen.pending_dispatches);
        let queued = report.map_or(0, |r| r.queued_requests);
        let max_running = report.map_or(0, |r| r.max_running_requests);
        let waiting_downstream = report.map_or(0, |r| r.waiting_downstream.min(r.running_requests));
        let effective_running = report
            .filter(|r| r.dp.len() > 1)
            .map(|r| {
                r.running_requests
                    .saturating_add(chosen.pending_dispatches)
                    .max(dp_running)
            })
            .unwrap_or(dp_running);
        let kv_busy = super::policy::kv_utilization(chosen, &snapshot);
        let req_busy = if max_running > 0 {
            ((effective_running.saturating_add(queued)) as f64) / (max_running as f64)
        } else {
            0.0
        };
        let busy_ratio = req_busy.max(kv_busy);
        let self_req_busy = if max_running > 0 {
            let self_running = effective_running.saturating_sub(waiting_downstream);
            let attributed_queued = if waiting_downstream > 0 && effective_running > 0 {
                (queued as f64) * ((self_running as f64) / (effective_running as f64))
            } else {
                queued as f64
            };
            ((self_running as f64) + attributed_queued) / (max_running as f64)
        } else {
            0.0
        };
        let self_busy_ratio = self_req_busy.max(kv_busy);
        let matched = chosen.cache_matched_tokens;
        let uncached = total_tokens.saturating_sub(matched);
        let hit_ratio = if total_tokens > 0 {
            (matched as f64) / (total_tokens as f64)
        } else {
            0.0
        };
        let pending_commit = if save_decision {
            None
        } else {
            Some(RouteDecisionCommit::new(pending_actions))
        };
        Ok(Some(RoleRouteEvaluation {
            role: role.to_owned(),
            interface: interface.to_owned(),
            selected: chosen.target.clone(),
            policy_name: policy_name.map(str::to_owned),
            matched_tokens: matched,
            device_tokens: chosen.cache_device_tokens,
            host_tokens: chosen.cache_host_tokens,
            uncached_tokens: uncached,
            hit_ratio,
            running_requests: dp_running,
            queued_requests: queued,
            max_running_requests: max_running,
            busy_ratio,
            waiting_downstream,
            self_busy_ratio,
            pending_commit,
        }))
    }

    /// Generic Control Flow API: jointly evaluate an ordered chain of roles that
    /// share the same `GlobalParameters` name (e.g. producer -> consumer).
    /// Each role runs its own declared `_interface_loadbalance` policy and
    /// `LoadBalanceSpec` strategy with live DP load and cache affinity hits,
    /// propagating the previous hop's chosen host IP as `upstream_host_ip`.
    ///
    /// Stops early if any hop has no available replica (callers inspect `by_role`
    /// directly instead of invoking a separate liveness check). When `save_decision == false`,
    /// none of the hops persist state until `RoleGroupRouteEvaluation::commit_async()` is called.
    #[allow(clippy::too_many_arguments)]
    pub async fn evaluate_role_group_route_async(
        &self,
        parameter: &str,
        role_interfaces: &[(&str, &str, &LoadBalanceSpec)],
        session_id: &str,
        request_key: Option<&RequestKey>,
        total_tokens: usize,
        hits_by_role: &std::collections::BTreeMap<
            String,
            Vec<omni_flow_data_flow_v2::global_param::metadata::redis::RoleAffinityHit>,
        >,
        fresh: bool,
        save_decision: bool,
    ) -> Result<RoleGroupRouteEvaluation> {
        self.evaluate_role_group_route_with_affinity_async(
            parameter,
            role_interfaces,
            session_id,
            request_key,
            total_tokens,
            hits_by_role,
            None,
            fresh,
            save_decision,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn evaluate_role_group_route_with_affinity_async(
        &self,
        parameter: &str,
        role_interfaces: &[(&str, &str, &LoadBalanceSpec)],
        session_id: &str,
        request_key: Option<&RequestKey>,
        total_tokens: usize,
        hits_by_role: &std::collections::BTreeMap<
            String,
            Vec<omni_flow_data_flow_v2::global_param::metadata::redis::RoleAffinityHit>,
        >,
        affinity_ctx: Option<&RouteAffinityContext>,
        fresh: bool,
        save_decision: bool,
    ) -> Result<RoleGroupRouteEvaluation> {
        let mut evaluated = Vec::with_capacity(role_interfaces.len());
        let mut prev_host: Option<String> = None;
        for &(role, interface, spec) in role_interfaces {
            let role_hits = hits_by_role
                .get(role)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            if let Some(eval) = self
                .evaluate_role_route_with_affinity_async(
                    role,
                    interface,
                    spec,
                    session_id,
                    request_key,
                    total_tokens,
                    role_hits,
                    prev_host.as_deref(),
                    affinity_ctx,
                    fresh,
                    save_decision,
                )
                .await?
            {
                prev_host = Some(eval.selected.ip.clone());
                evaluated.push(eval);
            } else {
                break;
            }
        }
        Ok(RoleGroupRouteEvaluation {
            parameter: parameter.to_owned(),
            roles: evaluated,
        })
    }

    /// Record an advisory pending dispatch for a route pre-evaluated and pinned
    /// by an ingress router (e.g. `entry.cache_route`) so concurrent evaluations
    /// observe immediate load feedback before the next telemetry heartbeat.
    pub fn note_evaluated_dispatch(&self, candidate: &RoleRouteCandidate) {
        self.note_evaluated_dispatch_with_uncached(candidate, 0);
    }
    pub fn note_evaluated_dispatch_with_uncached(
        &self,
        candidate: &RoleRouteCandidate,
        uncached_tokens: usize,
    ) {
        if !self.scheduling_config_arc().enabled {
            return;
        }
        if let Ok(mut estimates) = self.inner.dispatch_load.lock() {
            estimates.note_dispatch_with_uncached(
                &candidate.instance_id,
                &candidate.boot_id,
                candidate.dp_idx,
                uncached_tokens,
            );
        }
    }
    pub fn start(&self) -> Result<()> {
        let mut lifecycle = self
            .lifecycle
            .lock()
            .map_err(|_| DiscoveryError::Poisoned)?;
        if lifecycle.wake.is_some() {
            return Ok(());
        }
        let wake = Arc::new(Wake::default());
        let inner = self.inner.clone();
        let heartbeat_wake = wake.clone();
        let name = format!("ServiceRegistry-HB-{}", inner.config.role_name);
        lifecycle.heartbeat = Some(
            thread::Builder::new()
                .name(name)
                .spawn(move || {
                    let timeout =
                        Duration::from_secs_f64((inner.config.heartbeat_interval * 3.0).max(1.0));
                    let interval =
                        Duration::from_secs_f64(inner.config.heartbeat_interval.max(0.0));
                    let idle_interval = Duration::from_secs_f64(
                        (inner.healthy_timeout / 8.0).min(0.5),
                    )
                    .max(interval);
                    let mut connection = None;
                    let mut generation=inner.pool.generation();
                    let mut last_sent: Option<std::time::Instant> = None;
                    let mut last_fingerprint: Option<(i64, String, bool, Option<String>, Option<String>, Option<String>)> = None;
                    loop {
                        let current=inner.pool.generation();
                        if current!=generation {connection=None;generation=current;last_sent=None;}
                        let fingerprint = inner.current.lock().ok().map(|role| (
                            role.dp_size,
                            inner.effective_status(&role.status),
                            role.load.is_some(),
                            role.load_policy.clone(),
                            role.memory_manager.as_ref().map(|m| format!("{}:{:?}:{:?}", m.ip, m.port, m.ipc_path)),
                            role.deployment.as_ref().map(|d| format!("{}:{}", d.generation, d.member)),
                        ));
                        let should_send = last_sent.is_none_or(|at| at.elapsed() >= idle_interval)
                            || fingerprint != last_fingerprint
                            || connection.is_none();
                        if should_send {
                            let result = (|| {
                                if connection.is_none() {
                                    connection = Some(inner.pool.dedicated(timeout)?);
                                }
                                heartbeat(&inner, connection.as_mut().unwrap())
                            })();
                            match result {
                                Ok(()) => {
                                    last_sent = Some(std::time::Instant::now());
                                    last_fingerprint = fingerprint;
                                }
                                Err(error) => {
                                    connection = None;
                                    last_sent = None;
                                    inner.pool.invalidate_on_error(&error);
                                    if let Ok(mut last) = inner.last_background_error.lock() {
                                        *last = Some(error.to_string());
                                    }
                                }
                            }
                        }
                        if heartbeat_wake.wait(interval) {
                            break;
                        }
                    }
                })
                .map_err(|error| DiscoveryError::Invalid(error.to_string()))?,
        );
        if self.inner.config.query_interval > 0.0 {
            let inner = self.inner.clone();
            let query_wake = wake.clone();
            let name = format!("ServiceRegistry-Query-{}", inner.config.role_name);
            match thread::Builder::new().name(name).spawn(move || {
                // Wake before the readiness freshness window elapses so active
                // single-replica routes do not hit a periodic expiry gap between
                // background refreshes while preserving the exact TTL on stall.
                let interval = Duration::from_secs_f64((readiness_interval(&inner) * 0.5).max(0.005));
                let mut connection = None;
                let mut generation=inner.pool.generation();
                let mut last_rev: Option<u64> = None;
                let mut last_full_refresh: Option<std::time::Instant> = None;
                loop {
                    let current=inner.pool.generation();
                    if current!=generation {
                        connection=None;
                        generation=current;
                        last_rev=None;
                        last_full_refresh=None;
                    }
                    let result = (|| {
                        if connection.is_none() {
                            connection = Some(inner.pool.dedicated(Duration::from_secs(1))?);
                        }
                        // Safety-net full snapshot cadence: bounded below half of
                        // scheduling max_age_s so idle load keepalives stay fresh
                        // without bumping topology_rev or spamming 40 Hz HGETALL.
                        let max_age_s = inner
                            .scheduling
                            .read()
                            .map(|s| (s.report_interval_ms as f64 / 100.0).max(1.0))
                            .unwrap_or(1.0);
                        let periodic_fallback = Duration::from_secs_f64(
                            (inner.healthy_timeout / 4.0)
                                .min(max_age_s * 0.45)
                                .min(1.0),
                        )
                        .max(interval);
                        let conn = connection.as_mut().unwrap();
                        let lease_near_expiry = inner
                            .readiness
                            .lock()
                            .map_err(|_| DiscoveryError::Poisoned)?
                            .values()
                            .any(|(g, obs)| {
                                *g != current
                                    || obs.lease_remaining().is_some_and(|rem| {
                                        rem <= periodic_fallback.as_secs_f64() * 2.0
                                    })
                            });
                        let must_full = last_full_refresh
                            .is_none_or(|at| at.elapsed() >= periodic_fallback)
                            || !inner.cache_warmed.load(Ordering::Acquire)
                            || lease_near_expiry;
                        let observed_rev: Option<u64> = redis::cmd("GET")
                            .arg(inner.key_space.topology_rev())
                            .query(conn)?;
                        if !must_full && observed_rev.is_some() && observed_rev == last_rev {
                            let verified_now = std::time::Instant::now();
                            let mut ready = inner
                                .readiness
                                .lock()
                                .map_err(|_| DiscoveryError::Poisoned)?;
                            for (sock_gen, obs) in ready.values_mut() {
                                if *sock_gen == current {
                                    obs.touch_verified(verified_now);
                                }
                            }
                            return Ok::<_, DiscoveryError>(());
                        }
                        // Read topology_rev BEFORE load_all_roles so any concurrent
                        // mutation during the snapshot bumps rev past observed_rev
                        // and triggers an immediate full reload on the next tick.
                        let snapshot = load_all_roles(&inner, conn, true)?;
                        refresh_readiness(&inner,&snapshot,conn)?;
                        let sched_key = scheduling_config_key_for(&inner);
                        if let Ok(Some(raw)) = redis::cmd("GET")
                            .arg(&sched_key)
                            .query::<Option<String>>(conn)
                        {
                            let unchanged = inner
                                .scheduling_raw
                                .lock()
                                .ok()
                                .is_some_and(|prev| prev.as_deref() == Some(raw.as_str()));
                            if !unchanged {
                                if let Ok(parsed) = serde_json::from_str::<super::load::SchedulingConfig>(&raw) {
                                    if parsed.validate().is_ok() {
                                        if let Ok(mut guard) = inner.scheduling.write() {
                                            *guard = Arc::new(parsed);
                                        }
                                        if let Ok(mut raw_guard) = inner.scheduling_raw.lock() {
                                            *raw_guard = Some(raw);
                                        }
                                    }
                                }
                            }
                        }
                        let live=snapshot.values().flat_map(|replicas|replicas.values()).flat_map(|meta|
                            (0..meta.dp_size).map(|dp|(meta.instance_id.clone(),meta.boot_id.clone(),dp))).collect();
                        inner.dispatch_load.lock().map_err(|_|DiscoveryError::Poisoned)?.retain(&live);
                        *inner.cache.write().map_err(|_| DiscoveryError::Poisoned)? = snapshot;
                        inner.cache_warmed.store(true, Ordering::Release);
                        last_rev = observed_rev;
                        last_full_refresh = Some(std::time::Instant::now());
                        Ok::<_, DiscoveryError>(())
                    })();
                    if let Err(error) = result {
                        connection = None;
                        last_rev = None;
                        last_full_refresh = None;
                        inner.pool.invalidate_on_error(&error);
                        if let Ok(mut last) = inner.last_background_error.lock() {
                            *last = Some(error.to_string());
                        }
                    }
                    if query_wake.wait(interval) {
                        break;
                    }
                }
            }) {
                Ok(thread) => lifecycle.query = Some(thread),
                Err(error) => {
                    wake.stop();
                    if let Some(thread) = lifecycle.heartbeat.take() {
                        let _ = thread.join();
                    }
                    return Err(DiscoveryError::Invalid(error.to_string()));
                }
            }
        }
        let inner = self.inner.clone();
        let load_stop = tokio_util::sync::CancellationToken::new();
        let task_stop = load_stop.clone();
        let load_done = omni_native_runtime::io::submit(async move {
            let interval = Duration::from_millis(inner.config.scheduling.report_interval_ms);
            let mut last_published_fingerprint: Option<String> = None;
            let mut last_published_at = std::time::Instant::now() - Duration::from_secs(10);
            let max_age_ms = ((inner.config.scheduling.report_interval_ms as f64 / 100.0).max(1.0)
                * 500.0) as u64;
            let heartbeat_refresh = Duration::from_millis(
                inner
                    .config
                    .scheduling
                    .report_interval_ms
                    .saturating_mul(4)
                    .clamp(250, max_age_ms.max(250)),
            );
            loop {
                let provider = inner.load_provider.read().unwrap().clone();
                if let Some(provider) = provider {
                    let report = provider().await;
                    match report.and_then(|v| {
                        v.validate(inner.config.dp_size)?;
                        Ok(v)
                    }) {
                        Ok(report) => {
                            let mut dedup_report = report.clone();
                            dedup_report.sequence = 0;
                            dedup_report.sampled_at = 0.0;
                            match serde_json::to_string(&dedup_report) {
                                Ok(fingerprint) => {
                                    let fingerprint_changed = last_published_fingerprint.as_deref()
                                        != Some(fingerprint.as_str());
                                    let keepalive_due =
                                        last_published_at.elapsed() >= heartbeat_refresh;
                                    if fingerprint_changed || keepalive_due {
                                        let bump_rev = if fingerprint_changed { "1" } else { "0" };
                                        let payload = match serde_json::to_string(&report) {
                                            Ok(encoded) => encoded,
                                            Err(error) => {
                                                *inner.last_background_error.lock().unwrap() = Some(
                                                    DiscoveryError::Invalid(error.to_string())
                                                        .to_string(),
                                                );
                                                continue;
                                            }
                                        };
                                        let publish: Result<i64> = async {
                                            static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
                                            let script = SCRIPT.get_or_init(|| {
                                                redis::Script::new(
                                                    "if redis.call('EXISTS',KEYS[1])==1 and (redis.call('HGET',KEYS[1],'boot_id') or '')==ARGV[1] then redis.call('HSET',KEYS[1],'load',ARGV[2]); if ARGV[3]=='1' then redis.call('INCR',KEYS[2]) end; return 1 end return 0",
                                                )
                                            });
                                            let updated: i64 = inner.pool.invoke_script(
                                                script,
                                                vec![
                                                    inner.key_space.role_key(
                                                        &inner.config.role_name,
                                                        &inner.config.ip,
                                                        inner.config.port,
                                                    ),
                                                    inner.key_space.topology_rev(),
                                                ],
                                                vec![
                                                    inner.config.boot_id.clone(),
                                                    payload.clone(),
                                                    bump_rev.to_owned(),
                                                ],
                                            ).await?;
                                            Ok(updated)
                                        }
                                        .await;
                                        match publish {
                                            Ok(1) => {
                                                inner.current.lock().unwrap().load = Some(report);
                                                last_published_fingerprint = Some(fingerprint);
                                                last_published_at = std::time::Instant::now();
                                            }
                                            Ok(_) => {
                                                inner.current.lock().unwrap().load = Some(report);
                                            }
                                            Err(error) => {
                                                *inner.last_background_error.lock().unwrap() =
                                                    Some(error.to_string());
                                            }
                                        }
                                    }
                                }
                                Err(error) => {
                                    *inner.last_background_error.lock().unwrap() =
                                        Some(DiscoveryError::Invalid(error.to_string()).to_string());
                                }
                            }
                        }
                        Err(error) => {
                            *inner.last_background_error.lock().unwrap() = Some(error.to_string());
                        }
                    }
                }
                tokio::select! {
                    biased;
                    _ = task_stop.cancelled() => break,
                    _ = omni_native_runtime::io::sleep(interval) => {}
                }
            }
        });
        match load_done {
            Ok(done) => {
                lifecycle.load_stop = Some(load_stop);
                lifecycle.load_done = Some(done);
            }
            Err(error) => {
                wake.stop();
                for worker in [lifecycle.heartbeat.take(), lifecycle.query.take()]
                    .into_iter()
                    .flatten()
                {
                    let _ = worker.join();
                }
                return Err(DiscoveryError::Invalid(error.to_string()));
            }
        }
        lifecycle.wake = Some(wake);
        Ok(())
    }
    pub fn stop(&self) -> Result<()> {
        let mut lifecycle = self
            .lifecycle
            .lock()
            .map_err(|_| DiscoveryError::Poisoned)?;
        if let Some(wake) = lifecycle.wake.take() {
            wake.stop();
        }
        if let Some(stop) = lifecycle.load_stop.take() {
            stop.cancel();
        }
        if let Some(thread) = lifecycle.heartbeat.take() {
            thread
                .join()
                .map_err(|_| DiscoveryError::Invalid("heartbeat worker panicked".into()))?;
        }
        if let Some(thread) = lifecycle.query.take() {
            thread
                .join()
                .map_err(|_| DiscoveryError::Invalid("query worker panicked".into()))?;
        }
        if let Some(done) = lifecycle.load_done.take() {
            let _ = omni_native_runtime::task::block_on(done);
        }
        // Best-effort atomic deregistration of THIS exact boot_id on graceful
        // shutdown so scaled-down / converted replicas vanish immediately from
        // discovery instead of lingering for the full Sentinel TTL window.
        let config = &self.inner.config;
        let key = self.inner.key_space.role_key(&config.role_name, &config.ip, config.port);
        let index = self.inner.key_space.role_index(&config.role_name);
        let boot_id = &config.boot_id;
        if let Ok(mut conn) = self.inner.pool.dedicated(Duration::from_secs(2)) {
            let _ = redis::Script::new(
                r#"
                if (redis.call('HGET', KEYS[1], 'boot_id') or '') == ARGV[1] then
                    redis.call('DEL', KEYS[1])
                    redis.call('SREM', KEYS[2], KEYS[1])
                    redis.call('INCR', KEYS[3])
                    return 1
                end
                return 0
                "#,
            )
            .key(&key)
            .key(&index)
            .key(self.inner.key_space.topology_rev())
            .arg(boot_id)
            .invoke::<i64>(&mut conn);
        }
        Ok(())
    }
    pub fn heartbeat(&self) -> Result<()> {
        let mut connection = self.inner.pool.dedicated(Duration::from_secs_f64(
            (self.inner.config.heartbeat_interval * 3.0).max(1.0),
        ))?;
        heartbeat(&self.inner, &mut connection)
    }
    pub fn refresh_role_cache(&self) -> Result<()> {
        let mut connection = self.inner.pool.acquire()?;
        let snapshot = load_all_roles(&self.inner, &mut connection, true)?;
        refresh_readiness(&self.inner,&snapshot,&mut connection)?;
        *self
            .inner
            .cache
            .write()
            .map_err(|_| DiscoveryError::Poisoned)? = snapshot;
        Ok(())
    }
    pub fn load_role_from_redis(
        &self,
        role: &str,
        filter_unhealthy: bool,
    ) -> Result<IndexMap<String, RoleMeta>> {
        let mut connection = self.inner.pool.acquire()?;
        load_role(&self.inner, &mut connection, role, filter_unhealthy)
    }
    pub fn get_roles_by_name(&self, role: &str) -> Result<IndexMap<String, RoleMeta>> {
        if self.inner.config.query_interval > 0.0 {
            if let Some(snapshot) = self
                .inner
                .cache
                .read()
                .map_err(|_| DiscoveryError::Poisoned)?
                .get(role)
            {
                // A stalled refresh worker must not make an old heartbeat
                // appear healthy forever. Revalidate at consumption time;
                // stale snapshots fall back to the authoritative source.
                let now = timestamp();
                if snapshot.values().all(|meta| meta.is_healthy(now, self.inner.healthy_timeout)) {
                    return Ok(snapshot.clone());
                }
            }
        }
        let replicas = self.load_role_from_redis(role, true)?;
        if self.inner.config.query_interval > 0.0 && !replicas.is_empty() {
            self.inner
                .cache
                .write()
                .map_err(|_| DiscoveryError::Poisoned)?
                .insert(role.into(), replicas.clone());
        }
        Ok(replicas)
    }
    pub async fn get_roles_by_name_async(&self,role:&str)->Result<IndexMap<String,RoleMeta>> {
        if self.inner.config.query_interval>0.0 {
            if let Some(snapshot)=self.inner.cache.read().map_err(|_|DiscoveryError::Poisoned)?.get(role) {
                if snapshot.values().all(|meta|meta.is_healthy(timestamp(),self.inner.healthy_timeout)) {return Ok(snapshot.clone());}
            }
        }
        let replicas=self.load_role_async(role,true).await?;
        if self.inner.config.query_interval>0.0 && !replicas.is_empty() {
            self.inner.cache.write().map_err(|_|DiscoveryError::Poisoned)?.insert(role.into(),replicas.clone());
        }
        Ok(replicas)
    }
    pub fn get_role_meta(&self, role: &str, instance: Option<&str>) -> Result<Option<RoleMeta>> {
        let replicas = self.get_roles_by_name(role)?;
        Ok(instance
            .map(|instance| replicas.get(instance))
            .unwrap_or_else(|| replicas.values().next())
            .cloned())
    }
    pub fn get_role_address(&self, role: &str, instance: Option<&str>) -> Result<Option<String>> {
        Ok(self
            .get_role_meta(role, instance)?
            .map(|role| format!("{}:{}", role.ip, role.port)))
    }
    pub fn get_roles_addresses(&self, role: &str) -> Result<IndexMap<String, String>> {
        Ok(self
            .get_roles_by_name(role)?
            .into_iter()
            .map(|(instance, role)| (instance, format!("{}:{}", role.ip, role.port)))
            .collect())
    }
    pub fn get_all_roles(&self) -> Result<RoleInventory> {
        if self.inner.config.query_interval > 0.0 {
            Ok(self
                .inner
                .cache
                .read()
                .map_err(|_| DiscoveryError::Poisoned)?
                .clone())
        } else {
            let mut connection = self.inner.pool.acquire()?;
            load_all_roles(&self.inner, &mut connection, true)
        }
    }
    pub async fn get_all_roles_async(&self) -> Result<RoleInventory> {
        if self.inner.config.query_interval > 0.0 {
            let snapshot=self.get_all_roles()?;
            if !snapshot.is_empty() && snapshot.values().flat_map(|r|r.values()).all(|m|m.is_healthy(timestamp(),self.inner.healthy_timeout)) {return Ok(snapshot);}
        }
        self.load_all_roles_async(true).await
    }
    /// Resolve a declared subscription set without enumerating unrelated keys.
    /// Each role retains the existing heartbeat validation and authoritative
    /// fallback; this projection creates no separate inventory or freshness rule.
    pub async fn get_selected_roles_async<'a>(
        &self, roles: impl IntoIterator<Item = &'a str>,
    ) -> Result<RoleInventory> {
        let unique = roles.into_iter().collect::<BTreeSet<_>>();
        if unique.is_empty() {
            return Ok(IndexMap::new());
        }
        let fetched = futures_util::future::try_join_all(unique.into_iter().map(|role| async move {
            let replicas = self.get_roles_by_name_async(role).await?;
            Ok::<_, DiscoveryError>((role.to_owned(), replicas))
        }))
        .await?;
        let mut inventory = IndexMap::with_capacity(fetched.len());
        for (role, replicas) in fetched {
            if !replicas.is_empty() {
                inventory.insert(role, replicas);
            }
        }
        Ok(inventory)
    }
    pub async fn get_all_ttl_alive_roles_async(&self)->Result<RoleInventory> {
        self.load_all_roles_async(false).await
    }
    async fn load_all_roles_async(&self,filter_unhealthy:bool)->Result<RoleInventory> {
        let mut names_pipe = redis::pipe();
        names_pipe.cmd("SMEMBERS").arg(self.inner.key_space.role_names());
        let (known_roles,): (Vec<String>,) = self.inner.pool.query_pipeline(names_pipe).await?;
        if !known_roles.is_empty() {
            let mut roles = IndexMap::new();
            for role in known_roles {
                let replicas = self.load_role_async(&role, filter_unhealthy).await?;
                if !replicas.is_empty() { roles.insert(role, replicas); }
            }
            return Ok(roles);
        }
        let mut cursor=0u64;
        let mut roles=IndexMap::new();
        let index_pattern = self.inner.key_space.role_index_pattern();
        let index_prefix = self.inner.key_space.role_index_prefix();
        loop {
            let mut pipeline=redis::pipe();
            pipeline.cmd("SCAN").arg(cursor).arg("MATCH").arg(&index_pattern).arg("COUNT").arg(200);
            let ((next,keys),):((u64,Vec<String>),)=self.inner.pool.query_pipeline(pipeline).await?;
            for key in keys {
                let role=key.strip_prefix(&index_prefix).ok_or_else(||DiscoveryError::Invalid("role index prefix".into()))?;
                let replicas=self.load_role_async(role,filter_unhealthy).await?;
                if !replicas.is_empty() {roles.insert(role.into(),replicas);}
            }
            if next==0 {return Ok(roles);}
            cursor=next;
        }
    }
    async fn fetch_deployment_ready(
        &self,
        generation: &str,
        socket_generation: u64,
    ) -> Result<super::deployment::Observation> {
        if self.inner.config.query_interval <= 0.0 {
            return self
                .inner
                .pool
                .deployment_ready_in(&self.inner.key_space, generation, self.inner.healthy_timeout)
                .await;
        }
        let flight_key = (socket_generation, generation.to_owned());
        let flight = {
            let mut flights = self
                .inner
                .readiness_flights
                .lock()
                .map_err(|_| DiscoveryError::Poisoned)?;
            flights
                .entry(flight_key.clone())
                .or_insert_with(|| {
                    Arc::new(ReadinessFlight {
                        outcome: omni_native_runtime::io::StateMutex::new(None),
                    })
                })
                .clone()
        };
        let mut guard = flight.outcome.lock_async().await;
        if guard.is_none() {
            let result = self
                .inner
                .pool
                .deployment_ready_in(&self.inner.key_space, generation, self.inner.healthy_timeout)
                .await;
            if let Ok(proof) = &result {
                let mut cache = self
                    .inner
                    .readiness
                    .lock()
                    .map_err(|_| DiscoveryError::Poisoned)?;
                cache.retain(|_, (g, p)| {
                    *g == socket_generation && p.fresh(readiness_interval(&self.inner))
                });
                cache.insert(generation.to_owned(), (socket_generation, proof.clone()));
            }
            *guard = Some(result.map_err(|e| e.to_string()));
            if let Ok(mut flights) = self.inner.readiness_flights.lock() {
                if flights
                    .get(&flight_key)
                    .is_some_and(|current| Arc::ptr_eq(current, &flight))
                {
                    flights.remove(&flight_key);
                }
            }
        }
        match guard.as_ref().unwrap() {
            Ok(proof) => Ok(proof.clone()),
            Err(msg) => Err(DiscoveryError::Invalid(msg.clone())),
        }
    }
    /// Universal dispatch admission, before all policies, sticky bindings and
    /// the single-candidate fast path. Policies cannot opt out of this filter.
    async fn filter_dispatch_candidates(&self,mut replicas:IndexMap<String,RoleMeta>)->Result<IndexMap<String,RoleMeta>> {
        let now=timestamp();
        // Heartbeats originate on other hosts. Use the existing bounded
        // freshness window in both clock directions, matching roster READY;
        // a sub-millisecond clock lead must not remove a live route. Invalid
        // and out-of-window stamps still fail closed, including future stamps.
        replicas.retain(|_,meta|meta.dp_size>0 && meta.status=="healthy"
            && meta.heartbeat_ts.is_some_and(|stamp|stamp.is_finite()
                && (stamp-now).abs()<=self.inner.healthy_timeout)
            && meta.is_healthy(now,self.inner.healthy_timeout));
        let generations=replicas.values().filter_map(|m|m.deployment.as_ref().map(|r|r.generation.clone())).collect::<BTreeSet<_>>();
        if generations.is_empty() {return Ok(replicas);}
        let selected=&replicas;
        let ready=futures_util::future::try_join_all(generations.iter().map(|generation|async move {
            let socket_generation=self.inner.pool.generation();
            let cached=if self.inner.config.query_interval>0.0 {
                self.inner.readiness.lock().map_err(|_|DiscoveryError::Poisoned)?.get(generation)
                    .filter(|(g,proof)|*g==socket_generation && proof.fresh(readiness_interval(&self.inner))
                        && (!proof.ready() || selected.values().filter(|m|m.deployment.as_ref().is_some_and(|r|&r.generation==generation)).all(|m|proof.allows_in(&self.inner.key_space, m))))
                    .map(|(_,proof)|proof.clone())
            } else {None};
            let proof=match cached {
                Some(proof)=>proof,
                None => self.fetch_deployment_ready(generation, socket_generation).await?,
            };
            Ok::<_,DiscoveryError>((generation.clone(),proof))
        })).await?.into_iter().collect::<HashMap<_,_>>();
        replicas.retain(|_,meta|meta.deployment.as_ref().is_none_or(|r|
            ready.get(&r.generation).is_some_and(|proof|proof.allows_in(&self.inner.key_space, meta))));
        Ok(replicas)
    }
    async fn load_role_async(&self,role:&str,filter_unhealthy:bool)->Result<IndexMap<String,RoleMeta>> {
        let index = self.inner.key_space.role_index(role);
        let mut pipeline=redis::pipe();pipeline.cmd("SMEMBERS").arg(&index);
        let (keys,):(Vec<String>,)=self.inner.pool.query_pipeline(pipeline).await?;
        if keys.is_empty() {return Ok(IndexMap::new());}
        let now=timestamp();
        let mut pipeline=redis::pipe();
        for key in &keys {pipeline.cmd("HGETALL").arg(key);}
        let snapshots:Vec<Vec<(String,String)>>=self.inner.pool.query_pipeline(pipeline).await?;
        let (replicas,stale)=decode_role_snapshots(&self.inner,role,filter_unhealthy,now,keys,snapshots)?;
        if !stale.is_empty() {
            let mut pipeline=redis::pipe();pipeline.cmd("SREM").arg(&index).arg(stale).ignore();
            self.inner.pool.query_pipeline::<()>(pipeline).await?;
        }
        Ok(replicas)
    }
    pub fn get_all_ttl_alive_roles(&self) -> Result<RoleInventory> {
        let mut connection = self.inner.pool.acquire()?;
        load_all_roles(&self.inner, &mut connection, false)
    }

    fn register_cancel_graph_call_pipeline(
        key_space: &super::version::KeySpace,
        session: &str,
        gc: &str,
        ttl: i64,
    ) -> redis::Pipeline {
        let mut pipeline = redis::pipe();
        pipeline
            .atomic()
            .cmd("DEL")
            .arg(key_space.cancel_mark(session, gc))
            .ignore()
            .cmd("HSET")
            .arg(key_space.cancel_gc(session, gc))
            .arg("__graph__")
            .arg(json!({"session_id":session,"gc_id":gc}).to_string())
            .ignore()
            .cmd("EXPIRE")
            .arg(key_space.cancel_gc(session, gc))
            .arg(ttl.max(1))
            .ignore()
            .cmd("SADD")
            .arg(key_space.cancel_session(session))
            .arg(gc)
            .ignore()
            .cmd("EXPIRE")
            .arg(key_space.cancel_session(session))
            .arg(ttl.max(1))
            .ignore()
;
        pipeline
    }
    pub fn register_cancel_graph_call(&self, session: &str, gc: &str, ttl: i64) -> Result<()> {
        let mut connection = self.inner.pool.acquire()?;
        Self::register_cancel_graph_call_pipeline(&self.inner.key_space, session, gc, ttl).query::<()>(&mut *connection)?;
        Ok(())
    }
    /// Graph registration can clear an old cancellation mark on explicit reuse.
    /// Preserve local submission order with cancellation, including when the
    /// observer is dropped. Ordering is scoped to a session: session-wide reads and cancellation
    /// share all of that session's graph mutations. Independent physical key domains execute concurrently; legacy colon
    /// aliases deliberately share a lane. Redis IO for
    /// routing and independent metadata requests is submitted directly.
    async fn cancel_command<T: redis::FromRedisValue + Send + 'static>(
        &self, session: &str, command: redis::Cmd,
    ) -> Result<T> {
        let pool = self.inner.pool.clone();
        let reply = self.inner.cancel_commands.submit(cancel_ordering_key(session), async move {
            pool.query_command_in_runtime(command).await
        }).map_err(|e| DiscoveryError::Invalid(e.to_string()))?;
        reply.await.ok_or_else(|| DiscoveryError::Invalid("cancel command owner stopped".into()))?
    }
    async fn cancel_script<T: redis::FromRedisValue + Send + 'static>(
        &self,
        session: &str,
        script: &'static redis::Script,
        keys: Vec<String>,
        args: Vec<String>,
    ) -> Result<T> {
        let pool = self.inner.pool.clone();
        let reply = self.inner.cancel_commands.submit(cancel_ordering_key(session), async move {
            pool.invoke_script_in_runtime(script, keys, args).await
        }).map_err(|e| DiscoveryError::Invalid(e.to_string()))?;
        reply.await.ok_or_else(|| DiscoveryError::Invalid("cancel command owner stopped".into()))?
    }
    pub async fn register_cancel_graph_call_async(&self, session: &str, gc: &str, ttl: i64) -> Result<()> {
        let mark_key = self.inner.key_space.cancel_mark(session, gc);
        let gc_key = self.inner.key_space.cancel_gc(session, gc);
        let session_key = self.inner.key_space.cancel_session(session);
        let meta = json!({"session_id": session, "gc_id": gc}).to_string();
        let gc_arg = gc.to_owned();
        let ttl_arg = ttl.max(1).to_string();
        let inner = self.inner.clone();
        let reply = self
            .inner
            .cancel_commands
            .submit(cancel_ordering_key(session), async move {
                Self::coalesced_register_graph_in_runtime(
                    inner,
                    mark_key,
                    gc_key,
                    session_key,
                    meta,
                    gc_arg,
                    ttl_arg,
                )
                .await
            })
            .map_err(|e| DiscoveryError::Invalid(e.to_string()))?;
        reply
            .await
            .ok_or_else(|| DiscoveryError::Invalid("cancel command owner stopped".into()))?
    }
    async fn coalesced_register_graph_in_runtime(
        inner: Arc<Inner>,
        mark_key: String,
        gc_key: String,
        session_key: String,
        meta: String,
        gc_arg: String,
        ttl_arg: String,
    ) -> Result<()> {
        let (resolver, done) = crate::support::promise::promise();
        let start_leader = {
            let mut state = inner.register_graph_batch.lock().unwrap();
            state.pending.push((
                mark_key,
                gc_key,
                session_key,
                meta,
                gc_arg,
                ttl_arg,
                resolver,
            ));
            if state.in_flight {
                false
            } else {
                state.in_flight = true;
                true
            }
        };
        if start_leader {
            static SINGLE_SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
            static BATCH_SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
            let single_script = SINGLE_SCRIPT.get_or_init(|| redis::Script::new(REGISTER_GRAPH));
            let batch_script =
                BATCH_SCRIPT.get_or_init(|| redis::Script::new(REGISTER_GRAPH_BATCH));
            let leader_inner = inner.clone();
            // Run directly on the current Tokio IO runtime without crossing back to bridge-future.
            tokio::spawn(async move {
                loop {
                    let batch = {
                        let mut state = leader_inner.register_graph_batch.lock().unwrap();
                        if state.pending.is_empty() {
                            state.in_flight = false;
                            break;
                        }
                        if state.pending.len() <= 64 {
                            std::mem::take(&mut state.pending)
                        } else {
                            let rest = state.pending.split_off(64);
                            std::mem::replace(&mut state.pending, rest)
                        }
                    };
                    if batch.len() == 1 {
                        let (mk, gk, sk, meta, gc, ttl, resolver) =
                            batch.into_iter().next().unwrap();
                        let outcome: Result<()> = leader_inner
                            .pool
                            .invoke_script_in_runtime(
                                single_script,
                                vec![mk, gk, sk],
                                vec![meta, gc, ttl],
                            )
                            .await;
                        resolver.resolve(outcome);
                    } else {
                        let mut keys = Vec::with_capacity(batch.len() * 3);
                        let mut args = Vec::with_capacity(batch.len() * 3);
                        let mut resolvers = Vec::with_capacity(batch.len());
                        for (mk, gk, sk, meta, gc, ttl, resolver) in batch {
                            keys.push(mk);
                            keys.push(gk);
                            keys.push(sk);
                            args.push(meta);
                            args.push(gc);
                            args.push(ttl);
                            resolvers.push(resolver);
                        }
                        let outcome: Result<Vec<Option<String>>> = leader_inner
                            .pool
                            .invoke_script_in_runtime(batch_script, keys, args)
                            .await;
                        match outcome {
                            Ok(results) if results.len() == resolvers.len() => {
                                for (resolver, err) in resolvers.into_iter().zip(results) {
                                    match err {
                                        None => {
                                            resolver.resolve(Ok(()));
                                        }
                                        Some(msg) => {
                                            resolver.resolve(Err(DiscoveryError::Invalid(msg)));
                                        }
                                    }
                                }
                            }
                            Ok(_) => {
                                for resolver in resolvers {
                                    resolver.resolve(Err(DiscoveryError::Invalid(
                                        "register_graph batch cardinality mismatch".into(),
                                    )));
                                }
                            }
                            Err(error) => {
                                let msg = error.to_string();
                                for resolver in resolvers {
                                    resolver.resolve(Err(DiscoveryError::Invalid(msg.clone())));
                                }
                            }
                        }
                    }
                }
            });
        }
        done.await
            .ok_or_else(|| DiscoveryError::Invalid("register_graph coalescer stopped".into()))?
    }
    pub fn get_cancel_graph_calls(&self, session: &str, gc: Option<&str>) -> Result<Vec<String>> {
        omni_native_runtime::task::block_on(self.get_cancel_graph_calls_async(session,gc))
    }
    pub async fn get_cancel_graph_calls_async(&self, session: &str, gc: Option<&str>) -> Result<Vec<String>> {
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| redis::Script::new(GET_GRAPH_CALLS));
        // Read and repair the index in one atomic operation. A later register
        // cannot land between HEXISTS and stale SREM and lose its new index.
        let mut active:Vec<String>=self.cancel_script(
            session,
            script,
            vec![self.inner.key_space.cancel_session(session)],
            vec![
                self.inner.key_space.cancel_gc(session, ""),
                i32::from(gc.is_some()).to_string(),
                gc.unwrap_or("").to_owned(),
            ],
        ).await?;
        if gc.is_none(){active.sort();}
        Ok(active)
    }

    pub fn register_cancel_interface(
        &self,
        session: &str,
        gc: &str,
        interface: &str,
        route_path: &str,
        ttl: i64,
    ) -> Result<bool> {
        let config = &self.inner.config;
        let mut connection = self.inner.pool.acquire()?;
        let endpoint = json!({"session_id":session,"gc_id":gc,"role":config.role_name,"ip":config.ip,"port":config.port,"ipc_path":config.ipc_path,"interface":interface,"route_path":route_path});
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| redis::Script::new(REGISTER_AND_RETAIN_CANCEL_ROUTE));
        let member = format!("{}:{}|{interface}", config.ip, config.port);
        let mark: Option<String> = script
            .key(self.inner.key_space.cancel_gc(session, gc))
            .key(self.inner.key_space.resident_cancel(session))
            .key(self.inner.key_space.cancel_mark(session, gc))
            .arg(member)
            .arg(endpoint.to_string())
            .arg(ttl.max(1))
            .invoke(&mut *connection)?;
        Ok(mark.is_some_and(|value| !value.is_empty()))
    }
    pub fn mark_cancelled_graph_calls(&self, session: &str, ids: &[String], ttl: i64) -> Result<()> {
        omni_native_runtime::task::block_on(self.mark_cancelled_graph_calls_async(session,ids,ttl))
    }
    pub async fn mark_cancelled_graph_calls_async(&self, session: &str, ids: &[String], ttl: i64) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| redis::Script::new(MARK_GRAPHS));
        self.cancel_script::<()>(
            session,
            script,
            ids.iter().map(|gc| self.inner.key_space.cancel_mark(session, gc)).collect(),
            vec![ttl.max(1).to_string()],
        ).await?;
        Ok(())
    }
    pub fn mark_cancelled_graph_call(&self, session: &str, gc: &str, ttl: i64) -> Result<()> {
        self.mark_cancelled_graph_calls(session, &[gc.into()], ttl)
    }
    /// One role batch: register actual business routes and query all marks in
    /// the same atomic pipeline. Ordering is exactly the caller's row order.
    pub async fn cancel_checks_async(&self, rows: &[(RequestKey, Option<String>)]) -> Result<Vec<bool>> {
        if rows.is_empty() { return Ok(vec![]); }
        if rows.iter().all(|(_, interface)| interface.is_none()) {
            let keys: Vec<String> = rows
                .iter()
                .map(|(r, _)| self.inner.key_space.cancel_mark(r.session_id(), r.gc_id()))
                .collect();
            return self.coalesced_cancel_mget_async(keys).await;
        }
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| redis::Script::new(CANCEL_CHECKS_PUBLISH_AND_MGET));
        let config = &self.inner.config;
        let mut results = Vec::with_capacity(rows.len());
        for chunk in rows.chunks(256) {
            let mut keys = Vec::with_capacity(chunk.len() * 3);
            let mut args = Vec::with_capacity(2 + chunk.len() * 3);
            for (request, _) in chunk {
                keys.push(self.inner.key_space.cancel_mark(request.session_id(), request.gc_id()));
            }
            args.push(chunk.len().to_string());
            args.push(crate::hyperparams::roles::CANCEL_RESIDENT_ROUTE_TTL_S.to_string());
            for (request, interface) in chunk {
                if let Some(interface) = interface {
                    let (session, gc) = (request.session_id(), request.gc_id());
                    keys.push(self.inner.key_space.cancel_gc(session, gc));
                    keys.push(self.inner.key_space.resident_cancel(session));
                    let endpoint = json!({
                        "session_id": session,
                        "gc_id": gc,
                        "role": config.role_name,
                        "ip": config.ip,
                        "port": config.port,
                        "ipc_path": config.ipc_path,
                        "interface": interface,
                        "route_path": "/_cancel_graph_call_"
                    })
                    .to_string();
                    let member = format!("{}:{}|{interface}", config.ip, config.port);
                    args.push("1".to_owned());
                    args.push(member);
                    args.push(endpoint);
                } else {
                    args.push("0".to_owned());
                }
            }
            let marks: Vec<Option<String>> = self.inner.pool.invoke_script(script, keys, args).await?;
            results.extend(marks.into_iter().map(|mark| mark.is_some_and(|v| !v.is_empty())));
        }
        Ok(results)
    }
    async fn coalesced_cancel_mget_async(&self, keys: Vec<String>) -> Result<Vec<bool>> {
        let (resolver, done) = crate::support::promise::promise();
        let start_leader = {
            let mut state = self.inner.cancel_mget.lock().unwrap();
            state.pending.push((keys, resolver));
            if state.in_flight {
                false
            } else {
                state.in_flight = true;
                true
            }
        };
        if start_leader {
            let inner = self.inner.clone();
            let submit_result = omni_native_runtime::io::submit(async move {
                loop {
                    let batch = {
                        let mut state = inner.cancel_mget.lock().unwrap();
                        if state.pending.is_empty() {
                            state.in_flight = false;
                            break;
                        }
                        std::mem::take(&mut state.pending)
                    };
                    let total_keys: usize = batch.iter().map(|(k, _)| k.len()).sum();
                    let mut cmd = redis::cmd("MGET");
                    for (keys, _) in &batch {
                        for key in keys {
                            cmd.arg(key);
                        }
                    }
                    let outcome: Result<Vec<Option<String>>> = inner
                        .pool
                        .query_command_in_runtime(cmd)
                        .await
                        .map_err(Into::into);
                    match outcome {
                        Ok(marks) if marks.len() == total_keys => {
                            let mut iter = marks.into_iter();
                            for (keys, resolver) in batch {
                                let slice: Vec<bool> = iter
                                    .by_ref()
                                    .take(keys.len())
                                    .map(|m| m.is_some_and(|v| !v.is_empty()))
                                    .collect();
                                resolver.resolve(Ok(slice));
                            }
                        }
                        Ok(_) => {
                            for (_, resolver) in batch {
                                resolver.resolve(Err(DiscoveryError::Invalid(
                                    "cancel MGET cardinality mismatch".into(),
                                )));
                            }
                        }
                        Err(error) => {
                            let msg = error.to_string();
                            for (_, resolver) in batch {
                                resolver.resolve(Err(DiscoveryError::Invalid(msg.clone())));
                            }
                        }
                    }
                }
            });
            if let Err(error) = submit_result {
                let drained = {
                    let mut state = self.inner.cancel_mget.lock().unwrap();
                    state.in_flight = false;
                    std::mem::take(&mut state.pending)
                };
                let msg = format!("cancel mget runtime submit failed: {error}");
                for (_, resolver) in drained {
                    resolver.resolve(Err(DiscoveryError::Invalid(msg.clone())));
                }
            }
        }
        done.await
            .ok_or_else(|| DiscoveryError::Invalid("cancel MGET coalescer stopped".into()))?
    }
    pub fn is_cancelled_graph_call(&self, session: &str, gc: &str) -> Result<bool> {
        let mut connection = self.inner.pool.acquire()?;
        let value: Option<String> = redis::cmd("GET")
            .arg(self.inner.key_space.cancel_mark(session, gc))
            .query(&mut *connection)?;
        Ok(value.is_some_and(|value| !value.is_empty()))
    }
    pub fn get_cancel_interfaces(&self, session: &str, gc: Option<&str>) -> Result<Vec<Value>> {
        omni_native_runtime::task::block_on(self.get_cancel_interfaces_async(session,gc))
    }
    pub async fn get_cancel_interfaces_async(&self, session: &str, gc: Option<&str>) -> Result<Vec<Value>> {
        let ids = if let Some(gc) = gc {
            vec![gc.into()]
        } else {
            self.get_cancel_graph_calls_async(session, None).await?
        };
        if ids.is_empty() {
            return Ok(vec![]);
        }
        let mut pipeline = redis::pipe();
        for gc in ids {
            pipeline.cmd("HGETALL").arg(self.inner.key_space.cancel_gc(session, &gc));
        }
        let snapshots: Vec<Vec<(String, String)>> = self.inner.pool.query_pipeline(pipeline).await?;
        Ok(snapshots
            .into_iter()
            .flatten()
            .filter(|(field, _)| field != "__graph__")
            .filter_map(|(_, value)| serde_json::from_str::<Value>(&value).ok())
            .filter(|value| {
                value.is_object()
                    && value.get("session_id").and_then(Value::as_str) == Some(session)
            })
            .collect())
    }
    /// One endpoint per role instance/interface survives activation teardown.
    /// This is routing metadata only; native compute owners decide generation
    /// validity and retain the physical release fence.
    pub async fn retain_cancel_interface_async(&self,session:&str,gc:&str,interface:&str,ttl:i64)->Result<bool> {
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| redis::Script::new(RETAIN_CANCEL_ROUTE));
        let config=&self.inner.config;
        let endpoint=json!({"session_id":session,"gc_id":gc,"role":config.role_name,
            "ip":config.ip,"port":config.port,"ipc_path":config.ipc_path,"interface":interface,"route_path":"/_cancel_graph_call_"});
        let key=self.inner.key_space.resident_cancel(session);
        // One atomic routing operation: retain the endpoint, extend (never
        // shorten) its lifetime, and observe cancellation. Plain EXPIRE keeps
        // this contract compatible with Redis 6; NX/GT options require Redis 7.
        let mark:Option<String>=self.cancel_script(
            session,
            script,
            vec![key, self.inner.key_space.cancel_mark(session, gc)],
            vec![
                format!("{}:{}|{interface}", config.ip, config.port),
                endpoint.to_string(),
                ttl.max(1).to_string(),
            ],
        ).await?;
        Ok(mark.is_some_and(|value|!value.is_empty()))
    }
    pub async fn get_resident_cancel_interfaces_async(&self,session:&str,gc:Option<&str>)->Result<Vec<Value>> {
        let rows:Vec<String>=self.cancel_command(session,redis::cmd("HVALS").arg(self.inner.key_space.resident_cancel(session)).clone()).await?;
        Ok(rows.into_iter().filter_map(|row|serde_json::from_str::<Value>(&row).ok())
            .filter(|row|row["session_id"].as_str()==Some(session) && gc.is_none_or(|gc|row["gc_id"].as_str()==Some(gc))).collect())
    }
    pub async fn remove_resident_cancel_async(&self, session: &str) -> Result<()> {
        self.cancel_command::<()>(
            session,
            redis::cmd("DEL")
                .arg(self.inner.key_space.resident_cancel(session))
                .clone(),
        )
        .await
    }
    fn remove_cancel_graph_call_pipeline(
        key_space: &super::version::KeySpace,
        session: &str,
        gc: &str,
    ) -> redis::Pipeline {
        let mut pipeline = redis::pipe();
        pipeline
            .atomic()
            .cmd("DEL")
            .arg(key_space.cancel_gc(session, gc))
            .ignore()
            .cmd("SREM")
            .arg(key_space.cancel_session(session))
            .arg(gc)
            .ignore()
;
        pipeline
    }
    pub fn remove_cancel_graph_call(&self, session: &str, gc: &str) -> Result<()> {
        let mut connection = self.inner.pool.acquire()?;
        Self::remove_cancel_graph_call_pipeline(&self.inner.key_space, session, gc).query::<()>(&mut *connection)?;
        Ok(())
    }
    pub async fn remove_cancel_graph_call_async(&self, session: &str, gc: &str) -> Result<()> {
        let gc_key = self.inner.key_space.cancel_gc(session, gc);
        let session_key = self.inner.key_space.cancel_session(session);
        let gc_arg = gc.to_owned();
        let inner = self.inner.clone();
        let reply = self
            .inner
            .cancel_commands
            .submit(cancel_ordering_key(session), async move {
                Self::coalesced_remove_graph_in_runtime(inner, gc_key, session_key, gc_arg).await
            })
            .map_err(|e| DiscoveryError::Invalid(e.to_string()))?;
        reply
            .await
            .ok_or_else(|| DiscoveryError::Invalid("cancel command owner stopped".into()))?
    }
    async fn coalesced_remove_graph_in_runtime(
        inner: Arc<Inner>,
        gc_key: String,
        session_key: String,
        gc_arg: String,
    ) -> Result<()> {
        let (resolver, done) = crate::support::promise::promise();
        let start_leader = {
            let mut state = inner.remove_graph_batch.lock().unwrap();
            state.pending.push((gc_key, session_key, gc_arg, resolver));
            if state.in_flight {
                false
            } else {
                state.in_flight = true;
                true
            }
        };
        if start_leader {
            static SINGLE_SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
            static BATCH_SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
            let single_script = SINGLE_SCRIPT.get_or_init(|| redis::Script::new(REMOVE_GRAPH));
            let batch_script = BATCH_SCRIPT.get_or_init(|| redis::Script::new(REMOVE_GRAPH_BATCH));
            let leader_inner = inner.clone();
            tokio::spawn(async move {
                loop {
                    let batch = {
                        let mut state = leader_inner.remove_graph_batch.lock().unwrap();
                        if state.pending.is_empty() {
                            state.in_flight = false;
                            break;
                        }
                        if state.pending.len() <= 64 {
                            std::mem::take(&mut state.pending)
                        } else {
                            let rest = state.pending.split_off(64);
                            std::mem::replace(&mut state.pending, rest)
                        }
                    };
                    if batch.len() == 1 {
                        let (gk, sk, gc, resolver) = batch.into_iter().next().unwrap();
                        let outcome: Result<()> = leader_inner
                            .pool
                            .invoke_script_in_runtime(single_script, vec![gk, sk], vec![gc])
                            .await;
                        resolver.resolve(outcome);
                    } else {
                        let mut keys = Vec::with_capacity(batch.len() * 2);
                        let mut args = Vec::with_capacity(batch.len());
                        let mut resolvers = Vec::with_capacity(batch.len());
                        for (gk, sk, gc, resolver) in batch {
                            keys.push(gk);
                            keys.push(sk);
                            args.push(gc);
                            resolvers.push(resolver);
                        }
                        let outcome: Result<Vec<Option<String>>> = leader_inner
                            .pool
                            .invoke_script_in_runtime(batch_script, keys, args)
                            .await;
                        match outcome {
                            Ok(results) if results.len() == resolvers.len() => {
                                for (resolver, err) in resolvers.into_iter().zip(results) {
                                    match err {
                                        None => {
                                            resolver.resolve(Ok(()));
                                        }
                                        Some(msg) => {
                                            resolver.resolve(Err(DiscoveryError::Invalid(msg)));
                                        }
                                    }
                                }
                            }
                            Ok(_) => {
                                for resolver in resolvers {
                                    resolver.resolve(Err(DiscoveryError::Invalid(
                                        "remove_graph batch cardinality mismatch".into(),
                                    )));
                                }
                            }
                            Err(error) => {
                                let msg = error.to_string();
                                for resolver in resolvers {
                                    resolver.resolve(Err(DiscoveryError::Invalid(msg.clone())));
                                }
                            }
                        }
                    }
                }
            });
        }
        done.await
            .ok_or_else(|| DiscoveryError::Invalid("remove_graph coalescer stopped".into()))?
    }

    pub fn get_memory_manager_addresses(&self, role: &str) -> Result<Vec<(String, i64)>> {
        Ok(self
            .get_roles_by_name(role)?
            .into_values()
            .map(|role| (role.ip, role.port))
            .collect())
    }
    pub fn get_all_active_memory_manager_addresses(&self) -> Result<Vec<(String, i64)>> {
        let mut connection = self.inner.pool.acquire()?;
        Ok(load_all_roles(&self.inner, &mut connection, true)?
            .into_iter()
            .filter(|(role, _)| role == "memory_manager" || role.starts_with("memory_manager_"))
            .flat_map(|(_, replicas)| replicas.into_values().map(|role| (role.ip, role.port)))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect())
    }
    pub fn get_all_memory_manager_addresses(&self, role: &str) -> Vec<(String, i64)> {
        (|| {
            let mut connection = self.inner.pool.acquire()?;
            let members: Vec<String> = redis::cmd("SMEMBERS")
                .arg(self.inner.key_space.role_all_index(role))
                .query(&mut *connection)?;
            Ok::<_, DiscoveryError>(
                members
                    .into_iter()
                    .filter_map(|value| {
                        value
                            .rsplit_once(':')
                            .and_then(|(ip, port)| port.parse().ok().map(|port| (ip.into(), port)))
                    })
                    .collect(),
            )
        })()
        .unwrap_or_default()
    }
    pub fn remove_all_memory_manager_address(&self, ip: &str, port: i64, role: &str) -> bool {
        (|| {
            let mut connection = self.inner.pool.acquire()?;
            let removed: i64 = redis::cmd("SREM")
                .arg(self.inner.key_space.role_all_index(role))
                .arg(format!("{ip}:{port}"))
                .query(&mut *connection)?;
            Ok::<_, DiscoveryError>(removed > 0)
        })()
        .unwrap_or(false)
    }
    pub fn batch_get_mm_info(
        &self,
        addresses: &[(String, i64)],
    ) -> Result<IndexMap<(String, i64), (Option<i64>, Option<String>)>> {
        omni_native_runtime::task::block_on(self.batch_get_mm_info_async(addresses))
    }

    pub async fn batch_get_mm_info_async(&self, addresses: &[(String, i64)])
        -> Result<IndexMap<(String, i64), (Option<i64>, Option<String>)>> {
        if addresses.is_empty() { return Ok(IndexMap::new()); }
        let mut pipeline = redis::pipe();
        for (ip, port) in addresses { pipeline.cmd("HGETALL").arg(self.inner.key_space.mm_map(ip, *port)); }
        let snapshots: Result<Vec<Vec<(String, String)>>> = self.inner.pool.query_pipeline(pipeline).await;
        match snapshots {
            Ok(snapshots) => decode_mm_snapshots(addresses, snapshots),
            Err(_) => Ok(addresses.iter().cloned().map(|address| (address, (None, None))).collect()),
        }
    }

    /// Resolve all physical MM consumers for the selected GP role group.
    /// This does not choose or install a canonical data route.
    pub fn global_parameter_subscribers(
        &self,
        local_role: &str,
        plan_nodes: &BTreeSet<String>,
        consumer_roles: Option<&BTreeSet<String>>,
    ) -> Result<Vec<Value>> {
        omni_native_runtime::task::block_on(self.global_parameter_subscribers_async(local_role, plan_nodes, consumer_roles))
    }
    pub async fn global_parameter_subscribers_async(
        &self, local_role: &str, plan_nodes: &BTreeSet<String>,
        consumer_roles: Option<&BTreeSet<String>>,
    ) -> Result<Vec<Value>> {
        let roles = plan_nodes
            .iter()
            .filter_map(|node| node.split('.').next())
            .filter(|role| {
                *role != local_role
                    && consumer_roles.is_none_or(|consumers| consumers.contains(*role))
            })
            .collect::<BTreeSet<_>>();
        let inventory = self.get_selected_roles_async(roles.iter().copied()).await?;
        let mut endpoints = vec![];
        for role in roles {
            for meta in inventory
                .get(role)
                .into_iter()
                .flat_map(|replicas| replicas.values())
            {
                endpoints.push((role.to_owned(), meta.ip.clone(), meta.port));
            }
        }
        let keys = endpoints
            .iter()
            .map(|(_, ip, port)| (ip.clone(), *port))
            .collect::<Vec<_>>();
        let infos = self.batch_get_mm_info_async(&keys).await?;
        let mut seen = BTreeSet::new();
        let mut subscribers = vec![];
        for (role, ip, service_port) in endpoints {
            let Some((Some(port), ipc_path)) = infos
                .get(&(ip.clone(), service_port))
                .filter(|(port, _)| port.is_some_and(|port| port != 0))
            else {
                continue;
            };
            if seen.insert((role.clone(), ip.clone(), *port, ipc_path.clone())) {
                subscribers.push(json!({"role":role,"ip":ip,"port":port,"ipc_path":ipc_path}));
            }
        }
        Ok(subscribers)
    }

    pub fn get_route_path(
        &self,
        session: &str,
        requests: &RouteRequests,
        session_role_level_only: bool,
        request_meta: Option<&Value>,
        request_key: Option<&RequestKey>,
    ) -> Result<RoutePaths> {
        self.select_routes(
            session,
            requests,
            session_role_level_only,
            request_meta,
            request_key,
            false,
        )
        .map(|(paths, _)| paths)
    }
    pub fn get_route_candidates(
        &self,
        session: &str,
        requests: &RouteRequests,
        session_role_level_only: bool,
        request_meta: Option<&Value>,
        request_key: Option<&RequestKey>,
        fresh: bool,
    ) -> Result<RouteCandidates> {
        self.select_routes(
            session,
            requests,
            session_role_level_only,
            request_meta,
            request_key,
            fresh,
        )
        .map(|(_, candidates)| candidates)
    }
    /// Select routes with explicit control over whether routing state (e.g. session
    /// bindings, round-robin cursors, dispatch load, prefix affinity, or custom strategy
    /// state) is saved immediately (`save_decision = true`) or deferred onto the returned
    /// `RouteSelection` object (`save_decision = false`, call `.commit()` / `.commit_async()`).
    #[allow(clippy::too_many_arguments)]
    pub fn select_route_decision(
        &self,
        session: &str,
        requests: &RouteRequests,
        session_role_level_only: bool,
        request_meta: Option<&Value>,
        request_key: Option<&RequestKey>,
        fresh: bool,
        save_decision: bool,
    ) -> Result<RouteSelection> {
        omni_native_runtime::task::block_on(self.select_route_decision_async(
            session,
            requests,
            session_role_level_only,
            request_meta,
            request_key,
            fresh,
            save_decision,
        ))
    }
    #[allow(clippy::too_many_arguments)]
    pub async fn select_route_decision_async(
        &self,
        session: &str,
        requests: &RouteRequests,
        session_role_level_only: bool,
        request_meta: Option<&Value>,
        request_key: Option<&RequestKey>,
        fresh: bool,
        save_decision: bool,
    ) -> Result<RouteSelection> {
        self.select_routes_with_values_bound_commit_async(
            session,
            requests,
            session_role_level_only,
            request_meta,
            request_key,
            fresh,
            None,
            false,
            save_decision,
        )
        .await
    }
    fn select_routes(
        &self,
        session: &str,
        requests: &RouteRequests,
        session_role_level_only: bool,
        request_meta: Option<&Value>,
        request_key: Option<&RequestKey>,
        fresh: bool,
    ) -> Result<(RoutePaths, RouteCandidates)> {
        self.select_routes_with_values(
            session,
            requests,
            session_role_level_only,
            request_meta,
            request_key,
            fresh,
            None,
        )
    }
    pub(crate) fn select_routes_with_values(
        &self,
        session: &str,
        requests: &RouteRequests,
        session_role_level_only: bool,
        request_meta: Option<&Value>,
        request_key: Option<&RequestKey>,
        fresh: bool,
        values: Option<&HashMap<String, String>>,
    ) -> Result<(RoutePaths, RouteCandidates)> {
        omni_native_runtime::task::block_on(self.select_routes_with_values_async(session,requests,session_role_level_only,request_meta,request_key,fresh,values))
    }
    #[allow(clippy::too_many_arguments)]
    #[cfg(feature = "python")]
    pub(crate) fn select_routes_with_values_commit(
        &self,
        session: &str,
        requests: &RouteRequests,
        session_role_level_only: bool,
        request_meta: Option<&Value>,
        request_key: Option<&RequestKey>,
        fresh: bool,
        values: Option<&HashMap<String, String>>,
        save_decision: bool,
    ) -> Result<RouteSelection> {
        omni_native_runtime::task::block_on(self.select_routes_with_values_commit_async(
            session,
            requests,
            session_role_level_only,
            request_meta,
            request_key,
            fresh,
            values,
            save_decision,
        ))
    }
    pub(crate) async fn select_routes_with_values_async(
        &self,
        session: &str,
        requests: &RouteRequests,
        session_role_level_only: bool,
        request_meta: Option<&Value>,
        request_key: Option<&RequestKey>,
        fresh: bool,
        values: Option<&HashMap<String, String>>,
    ) -> Result<(RoutePaths, RouteCandidates)> {
        self.select_routes_with_values_bound_async(session,requests,session_role_level_only,request_meta,request_key,fresh,values,false).await
    }
    #[allow(clippy::too_many_arguments)]
    #[cfg(feature = "python")]
    pub(crate) async fn select_routes_with_values_commit_async(
        &self,
        session: &str,
        requests: &RouteRequests,
        session_role_level_only: bool,
        request_meta: Option<&Value>,
        request_key: Option<&RequestKey>,
        fresh: bool,
        values: Option<&HashMap<String, String>>,
        save_decision: bool,
    ) -> Result<RouteSelection> {
        self.select_routes_with_values_bound_commit_async(
            session,
            requests,
            session_role_level_only,
            request_meta,
            request_key,
            fresh,
            values,
            false,
            save_decision,
        )
        .await
    }
    pub(crate) async fn select_routes_with_values_bound_async(
        &self,
        session: &str,
        requests: &RouteRequests,
        session_role_level_only: bool,
        request_meta: Option<&Value>,
        request_key: Option<&RequestKey>,
        fresh: bool,
        values: Option<&HashMap<String, String>>,
        native_policy: bool,
    ) -> Result<(RoutePaths, RouteCandidates)> {
        let selection = self
            .select_routes_with_values_bound_commit_async(
                session,
                requests,
                session_role_level_only,
                request_meta,
                request_key,
                fresh,
                values,
                native_policy,
                true,
            )
            .await?;
        Ok((selection.paths, selection.candidates))
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn select_routes_with_values_bound_commit_async(
        &self,
        session: &str,
        requests: &RouteRequests,
        session_role_level_only: bool,
        request_meta: Option<&Value>,
        request_key: Option<&RequestKey>,
        fresh: bool,
        values: Option<&HashMap<String, String>>,
        native_policy: bool,
        save_decision: bool,
    ) -> Result<RouteSelection> {
        // Own guards and advisory predictions beyond observer cancellation.
        // Redis operations retain their own physical owners; routing must also
        // retain its topology fence until their results have been reconciled.
        let owner_diagnostic = request_key.map(|key|
            crate::observability::first_output::FirstOutput::once("discovery_route_owner", key))
            .unwrap_or_default();
        let has_custom = requests
            .values()
            .flat_map(|interfaces| interfaces.values())
            .any(|(spec, _)| spec.custom_name().is_some());
        if !fresh && !has_custom {
            if let Some((paths, candidates)) = self
                .try_select_single_cached_replica_async(session, requests, request_meta, request_key)
                .await?
            {
                owner_diagnostic.mark("owned_inputs_clone_start");
                owner_diagnostic.mark("owned_inputs_ready");
                owner_diagnostic.mark("owned_polled");
                owner_diagnostic.mark("owned_complete");
                return Ok(RouteSelection {
                    paths,
                    candidates,
                    pending_commit: (!save_decision).then(RouteDecisionCommit::default),
                });
            }
        }
        owner_diagnostic.mark("owned_inputs_clone_start");
        let registry = self.clone();
        let session = session.to_owned();
        let requests = requests.clone();
        let metadata = request_meta.cloned();
        let request_key = request_key.cloned();
        let values = values.cloned();
        owner_diagnostic.mark("owned_inputs_ready");
        let probe = crate::observability::probes::current_context();
        let mut operation = Box::pin(async move {
            owner_diagnostic.mark("owned_polled");
            let result = registry.select_routes_with_values_owned(&session, &requests, session_role_level_only,
                metadata, request_key.as_ref(), fresh, values.as_ref(), native_policy, save_decision).await;
            owner_diagnostic.mark("owned_complete");
            result
        });
        let operation = std::future::poll_fn(move |cx| {
            let _scope = crate::observability::probes::enter(probe.clone());
            std::future::Future::poll(operation.as_mut(), cx)
        });
        omni_native_runtime::task::submit_owned(operation)
            .map_err(|message| DiscoveryError::Invalid(message.into()))?.await
            .ok_or_else(|| DiscoveryError::Invalid("owned routing task stopped".into()))?
    }
    /// Fast path for cached, healthy, single-DP single-replica roles with no
    /// load policy. Holds no topology/prediction guard, so even if a deployment
    /// readiness proof needs a singleflight refresh it runs inline without
    /// spawning `submit_owned` or cloning request metadata.
    async fn try_select_single_cached_replica_async(
        &self,
        session: &str,
        requests: &RouteRequests,
        request_meta: Option<&Value>,
        request_key: Option<&RequestKey>,
    ) -> Result<Option<(RoutePaths, RouteCandidates)>> {
        if self.inner.config.query_interval <= 0.0 {
            return Ok(None);
        }
        if let Some(key) = request_key {
            if !session.is_empty() && session != key.session_id() {
                return Err(DiscoveryError::Invalid(
                    "session_id does not match request_key".into(),
                ));
            }
            if request_meta.is_some_and(|meta| !meta.is_object()) {
                return Err(DiscoveryError::Invalid("request_meta must be a mapping".into()));
            }
        }
        let now = timestamp();
        let mut pending_meta: Vec<(&String, RoleMeta, Option<String>)> =
            Vec::with_capacity(requests.len());
        {
            let cache = self.inner.cache.read().map_err(|_| DiscoveryError::Poisoned)?;
            for (role, interfaces) in requests {
                if interfaces
                    .values()
                    .any(|(spec, count)| *count != 1 || matches!(spec, LoadBalanceSpec::Broadcast))
                {
                    return Ok(None);
                }
                let Some(replicas) = cache.get(role) else {
                    return Ok(None);
                };
                if replicas.len() != 1 {
                    return Ok(None);
                }
                let meta = replicas.values().next().unwrap();
                if meta.dp_size != 1
                    || meta.status != "healthy"
                    || meta.load_policy.is_some()
                    || !meta.heartbeat_ts.is_some_and(|stamp| {
                        stamp.is_finite() && (stamp - now).abs() <= self.inner.healthy_timeout
                    })
                    || !meta.is_healthy(now, self.inner.healthy_timeout)
                {
                    return Ok(None);
                }
                let need_refresh = if let Some(member) = &meta.deployment {
                    let socket_generation = self.inner.pool.generation();
                    let cached = self
                        .inner
                        .readiness
                        .lock()
                        .map_err(|_| DiscoveryError::Poisoned)?
                        .get(&member.generation)
                        .filter(|(g, proof)| {
                            *g == socket_generation
                                && proof.fresh(readiness_interval(&self.inner))
                                && (!proof.ready() || proof.allows_in(&self.inner.key_space, meta))
                        })
                        .map(|(_, proof)| proof.allows_in(&self.inner.key_space, meta));
                    match cached {
                        Some(true) => None,
                        Some(false) => {
                            // Valid cached negative readiness proof: role is excluded.
                            continue;
                        }
                        None => Some(member.generation.clone()),
                    }
                } else {
                    None
                };
                pending_meta.push((role, meta.clone(), need_refresh));
            }
        }
        let mut paths = IndexMap::new();
        let mut candidates = IndexMap::new();
        for (role, meta, need_refresh) in pending_meta {
            if let Some(generation) = need_refresh {
                let socket_generation = self.inner.pool.generation();
                let proof = self
                    .fetch_deployment_ready(&generation, socket_generation)
                    .await?;
                if !proof.allows_in(&self.inner.key_space, &meta) {
                    continue;
                }
            }
            let interfaces = &requests[role];
            let mut role_paths = IndexMap::new();
            let mut role_candidates = IndexMap::new();
            for interface in interfaces.keys() {
                role_paths.insert(
                    interface.clone(),
                    vec![(meta.ip.clone(), meta.port, 0, meta.ipc_path.clone())],
                );
                role_candidates.insert(
                    interface.clone(),
                    vec![RoleRouteCandidate {
                        role: role.clone(),
                        instance_id: meta.instance_id.clone(),
                        boot_id: meta.boot_id.clone(),
                        ip: meta.ip.clone(),
                        port: meta.port,
                        dp_idx: 0,
                        ipc_path: meta.ipc_path.clone(),
                    }],
                );
            }
            paths.insert(role.clone(), role_paths);
            candidates.insert(role.clone(), role_candidates);
        }
        Ok(Some((paths, candidates)))
    }
    pub(crate) fn try_select_single_cached_candidate(
        &self,
        role: &str,
        spec: &LoadBalanceSpec,
    ) -> Option<RoleRouteCandidate> {
        if self.inner.config.query_interval <= 0.0
            || matches!(spec, LoadBalanceSpec::Broadcast)
            || spec.custom_name().is_some()
        {
            return None;
        }
        let now = timestamp();
        let cache = self.inner.cache.read().ok()?;
        let meta = self.single_healthy_cached_meta(&cache, role, now).ok()??;
        Some(RoleRouteCandidate {
            role: role.to_owned(),
            instance_id: meta.instance_id.clone(),
            boot_id: meta.boot_id.clone(),
            ip: meta.ip.clone(),
            port: meta.port,
            dp_idx: 0,
            ipc_path: meta.ipc_path.clone(),
        })
    }
    fn single_healthy_cached_meta<'a>(
        &self,
        cache: &'a IndexMap<String, IndexMap<String, RoleMeta>>,
        role: &str,
        now: f64,
    ) -> Result<Option<&'a RoleMeta>> {
        let Some(replicas) = cache.get(role) else {
            return Ok(None);
        };
        if replicas.len() != 1 {
            return Ok(None);
        }
        let meta = replicas.values().next().unwrap();
        if meta.dp_size != 1
            || meta.status != "healthy"
            || meta.load_policy.is_some()
            || !meta.heartbeat_ts.is_some_and(|stamp| {
                stamp.is_finite() && (stamp - now).abs() <= self.inner.healthy_timeout
            })
            || !meta.is_healthy(now, self.inner.healthy_timeout)
        {
            return Ok(None);
        }
        if let Some(member) = &meta.deployment {
            let socket_generation = self.inner.pool.generation();
            let ready = self
                .inner
                .readiness
                .lock()
                .map_err(|_| DiscoveryError::Poisoned)?
                .get(&member.generation)
                .is_some_and(|(gen, proof)| {
                    *gen == socket_generation
                        && proof.fresh(readiness_interval(&self.inner))
                        && proof.allows_in(&self.inner.key_space, meta)
                });
            if !ready {
                return Ok(None);
            }
        }
        Ok(Some(meta))
    }
    async fn select_routes_with_values_owned(
        &self, session: &str, requests: &RouteRequests, session_role_level_only: bool,
        request_meta: Option<Value>, request_key: Option<&RequestKey>, fresh: bool,
        values: Option<&HashMap<String, String>>, native_policy: bool, save_decision: bool,
    ) -> Result<RouteSelection> {
        let _=session_role_level_only; // Affinity is always shared across same-role interfaces.
        let trace = crate::observability::probes::RouteProbe::new("select_routes");
        let diagnostic = request_key.map(|key|
            crate::observability::first_output::FirstOutput::once("discovery_select_routes", key))
            .unwrap_or_default();
        diagnostic.mark("metadata_start");
        let mut metadata = request_meta;
        let session = if let Some(key) = request_key {
            if !session.is_empty() && session != key.session_id() {
                return Err(DiscoveryError::Invalid(
                    "session_id does not match request_key".into(),
                ));
            }
            let object = metadata
                .get_or_insert_with(|| json!({}))
                .as_object_mut()
                .ok_or_else(|| DiscoveryError::Invalid("request_meta must be a mapping".into()))?;
            object
                .entry("session_id")
                .or_insert_with(|| json!(key.session_id()));
            object.entry("gc_id").or_insert_with(|| json!(key.gc_id()));
            key.session_id()
        } else {
            session
        };
        diagnostic.mark("metadata_ready");
        let mut paths = IndexMap::new();
        let mut candidates = IndexMap::new();
        let mut pending_actions: Vec<Arc<dyn RouteCommitAction>> = Vec::new();
        for (role, interfaces) in requests {
            // FirstOutput keeps only the first occurrence of each mark.
            diagnostic.mark("replicas_start");
            let replicas = if fresh {
                self.load_role_async(role, true).await?
            } else {
                self.get_roles_by_name_async(role).await?
            };
            diagnostic.mark("replicas_loaded");
            let replicas=self.filter_dispatch_candidates(replicas).await?;
            diagnostic.mark("replicas_ready");
            trace.mark("replicas_ready");
            if replicas.is_empty() {
                continue;
            }
            let topology = role_replicas_hash(&replicas);
            let mut role_paths = IndexMap::new();
            let mut role_candidates = IndexMap::new();
            let mut keyed_results =
                HashMap::<(String, LoadBalanceSpec, String, i64), Vec<RouteAddress>>::new();
            for (interface, (spec, count)) in interfaces {
                // One executable DP needs neither an affinity key nor Redis
                // binding/strategy state. A single multi-DP process still does.
                if spec.custom_name().is_none()
                    && replicas.values().all(|m|m.load_policy.is_none()) && *count == 1 && !matches!(spec, LoadBalanceSpec::Broadcast)
                    && replicas.len() == 1 && replicas.values().next().unwrap().dp_size == 1 {
                    let meta = replicas.values().next().unwrap();
                    role_paths.insert(interface.clone(), vec![(meta.ip.clone(), meta.port, 0, meta.ipc_path.clone())]);
                    role_candidates.insert(interface.clone(), vec![RoleRouteCandidate {
                        role: role.clone(), instance_id: meta.instance_id.clone(), boot_id: meta.boot_id.clone(),
                        ip: meta.ip.clone(), port: meta.port, dp_idx: 0, ipc_path: meta.ipc_path.clone(),
                    }]);
                    continue;
                }
                // One bounded trace for the first nontrivial role/interface per
                // request, regardless of the number of subsequent routing calls.
                let selection_diagnostic = request_key.map(|key|
                    crate::observability::first_output::FirstOutput::once("discovery_role_selection", key))
                    .unwrap_or_default();
                selection_diagnostic.mark("selection_map_lock_start");
                let selection=self.inner.selection.lock().map_err(|_|DiscoveryError::Poisoned)?
                    .entry(role.clone()).or_insert_with(||Arc::new(RoutingCoordination::default())).clone();
                selection_diagnostic.mark("selection_map_ready");
                // Input affinity must never fall back to session metadata. The
                // caller passes a typed input snapshot under `inputs`.
                let input_key = spec.input_key_name().map(|key| {
                    values.and_then(|values| values.get(&super::utils::input_affinity_slot(key))).cloned()
                        .map(Ok).unwrap_or_else(|| super::utils::input_affinity_key(key,
                            metadata.as_ref().and_then(|meta| meta.get("inputs"))))
                }).transpose()?;
                // Same-role interfaces share affinity by routing identity, not
                // by interface name or sequential-consumption policy.
                let affinity_namespace=if let Some(key)=spec.input_key_name() {
                    super::utils::affinity_namespace("input",key)
                }else if let Some(key)=spec.route_key().filter(|key|*key!="req.session_id") {
                    super::utils::affinity_namespace("route",key)
                }else{String::new()};
                let strategy_interface=if spec.is_keyed() {affinity_namespace.as_str()}else{interface.as_str()};
                // Registration is a short map operation. Topology rebuild and
                // every Redis operation occur after releasing the global lock.
                let state = self.get_or_create_strategy_state(role, strategy_interface, spec)?;
                selection_diagnostic.mark("strategy_metadata_ready");
                selection_diagnostic.mark("topology_lock_start");
                let _topology = loop {
                    let read = selection.topology.read().await;
                    if *state.topology.lock_async().await == topology { break read; }
                    // Never upgrade a reader while retaining it: writers wait
                    // for all strategy users, including in-flight Redis IO.
                    drop(read);
                    let write = selection.topology.write().await;
                    let mut previous = state.topology.lock_async().await;
                    if *previous != topology {
                        state.strategy.update_role_async(&replicas).await?;
                        *previous = topology.clone();
                    }
                    drop(previous);
                    drop(write);
                };
                selection_diagnostic.mark("topology_lock_acquired");
                selection_diagnostic.mark("strategy_ready");
                trace.mark("strategy_ready");
                let value = input_key.unwrap_or_else(|| spec
                    .route_key()
                    .map(|route| {
                        values
                            .and_then(|values| values.get(route))
                            .cloned()
                            .unwrap_or_else(|| resolve_route_key(route, metadata.as_ref(), session))
                    })
                    .unwrap_or_else(|| session.into()));
                let affinity_gate = if spec.is_keyed() {
                    Some(selection.affinity_gate(strategy_interface, &value)?)
                } else { None };
                selection_diagnostic.mark("affinity_lock_start");
                let _affinity = match &affinity_gate {
                    Some(gate) => Some(gate.lock_async().await),
                    None => None,
                };
                selection_diagnostic.mark("affinity_lock_acquired");
                let cache_key = (
                    strategy_interface.to_string(),
                    spec.clone(),
                    value.clone(),
                    *count,
                );
                let scheduling_owned = self.scheduling_config_arc();
                let scheduling = scheduling_owned.as_ref();
                let mut slots=Vec::new();
                for meta in replicas.values() {for dp in 0..meta.dp_size {
                    slots.push((meta.ip.clone(),meta.port,dp,meta.ipc_path.clone()));
                }}
                slots.sort_by(|a,b|(&a.0,a.1,a.2).cmp(&(&b.0,b.1,b.2)));
                let note_dispatch = |selected: &[RouteAddress]| -> Result<()> {
                    if scheduling.enabled {
                        let mut estimates = self.inner.dispatch_load.lock().map_err(|_| DiscoveryError::Poisoned)?;
                        for (ip, port, dp, _) in selected {
                            if let Some(meta) = replicas.values().find(|meta| &meta.ip == ip && meta.port == *port) {
                                estimates.note_dispatch(&meta.instance_id, &meta.boot_id, *dp);
                            }
                        }
                    }
                    Ok(())
                };
                let targets_for_addrs = |selected: &[RouteAddress]| -> Vec<(RoleRouteCandidate, usize)> {
                    selected
                        .iter()
                        .filter_map(|(ip, port, dp, ipc)| {
                            replicas
                                .values()
                                .find(|meta| &meta.ip == ip && meta.port == *port)
                                .map(|meta| {
                                    (
                                        RoleRouteCandidate {
                                            role: role.clone(),
                                            instance_id: meta.instance_id.clone(),
                                            boot_id: meta.boot_id.clone(),
                                            ip: ip.clone(),
                                            port: *port,
                                            dp_idx: *dp,
                                            ipc_path: ipc.clone(),
                                        },
                                        0usize,
                                    )
                                })
                        })
                        .collect()
                };
                let affinity_candidates: Vec<_> = slots.iter().map(|(ip, port, dp, ipc)| {
                    let meta = replicas.values().find(|meta| &meta.ip == ip && meta.port == *port).unwrap();
                    RoleRouteCandidate { role: role.clone(), instance_id: meta.instance_id.clone(), boot_id: meta.boot_id.clone(),
                        ip: ip.clone(), port: *port, dp_idx: *dp, ipc_path: ipc.clone() }
                }).collect();
                let selected = if scheduling.enabled && !matches!(spec,LoadBalanceSpec::Broadcast) {
                    let policies:std::collections::BTreeSet<_>=replicas.values().map(|meta|meta.load_policy.clone()).collect();
                    if policies.len()>1 {return Err(DiscoveryError::Invalid("replicas disagree on _interface_loadbalance".into()));}
                    let policy_name=policies.iter().next().and_then(|p|p.as_deref());
                    let policy=if native_policy {super::policy::resolve_native(policy_name)?}else{super::policy::resolve(policy_name)?};
                    // Same physical affinity remains serialized, while unrelated
                    // requests no longer hold the role lock across Redis waits.
                    let effective_session_ttl = spec
                        .session_ttl_seconds()
                        .unwrap_or(scheduling.session_ttl_seconds);
                    let stateless_session = spec.is_keyed() && effective_session_ttl == 0;
                    let current_gc_id = request_key.map(|k| k.gc_id()).filter(|g| !g.is_empty());
                    let existing_with_gc = if !stateless_session && !keyed_results.contains_key(&cache_key) && *count == 1 {
                        if state.strategy.is_keyed() {
                            selection_diagnostic.mark("existing_await_start");
                            let existing = state
                                .strategy
                                .existing_with_gc_async(&value, &affinity_candidates, save_decision)
                                .await;
                            selection_diagnostic.mark("existing_await_returned");
                            existing?
                        } else { None }
                    } else { None };
                    let same_gc_bound = existing_with_gc
                        .as_ref()
                        .and_then(|(_, bound_gc)| bound_gc.as_deref())
                        .is_some_and(|bound_gc| current_gc_id == Some(bound_gc));
                    let existing = existing_with_gc.map(|(addr, _)| addr);
                    let cache_hints_for_role = extract_cache_affinity_hints_for_role(
                        metadata.as_ref(),
                        role,
                    );
                    let upstream_host_ip = extract_upstream_host_ip(metadata.as_ref());
                    let prefix_hash = if matches!(
                        policy_name,
                        Some("load_balance.requests_kv_cache_aware.v1" | "load_balance.requests_kv_prefix.v1")
                    )
                        && super::prefix_affinity::should_skip(
                            &scheduling.prefix_affinity,
                            &self.inner.config.redis_url,
                            affinity_candidates.len(),
                        )
                        .is_ok()
                    {
                        super::prefix_affinity::extract_system_prompt_hash(metadata.as_ref())
                    } else {
                        None
                    };
                    let prefix_scores = if existing.is_none() && !keyed_results.contains_key(&cache_key) {
                        if let Some(sys_hash) = prefix_hash.as_deref() {
                            self.inner
                                .prefix_affinity
                                .query_scores_in(
                                    &self.inner.pool,
                                    &self.inner.key_space,
                                    &scheduling.prefix_affinity,
                                    role,
                                    sys_hash,
                                    &affinity_candidates,
                                )
                                .await
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    selection_diagnostic.mark("selection_lock_start");
                    let role_selection = selection.selection.lock_async().await;
                    selection_diagnostic.mark("selection_lock_acquired");
                    selection_diagnostic.mark("policy_snapshot_start");
                    let mut snapshot={
                        let mut estimates=self.inner.dispatch_load.lock().map_err(|_|DiscoveryError::Poisoned)?;
                        selection_diagnostic.mark("policy_snapshot_lock_acquired");
                        let candidates=slots.iter().enumerate().map(|(slot_idx,(ip,port,dp,ipc))| {
                            let (instance_index,m)=replicas.values().enumerate().find(|(_,m)|&m.ip==ip && m.port==*port).unwrap();
                            let hit = cache_hints_for_role
                                .as_ref()
                                .and_then(|hits| match_replica_cache_hit(m, hits));
                            super::policy::CandidateLoad {
                                target:RoleRouteCandidate {role:role.clone(),instance_id:m.instance_id.clone(),boot_id:m.boot_id.clone(),ip:ip.clone(),port:*port,dp_idx:*dp,ipc_path:ipc.clone()},
                                instance_index,pending_dispatches:estimates.pending(&m.instance_id,&m.boot_id,*dp,m.load.as_ref().map_or(0,|r|r.sequence)),
                                pending_uncached_tokens:estimates.pending_uncached(&m.instance_id,&m.boot_id,*dp,m.load.as_ref().map_or(0,|r|r.sequence)),
                                prefix_affinity_score: prefix_scores.as_ref().and_then(|s| s.get(slot_idx)).copied().unwrap_or(0.0),
                                cache_matched_tokens: hit.map_or(0, |h| h.matched_tokens),
                                cache_device_tokens: hit.map_or(0, |h| h.device_tokens),
                                cache_host_tokens: hit.map_or(0, |h| h.host_tokens),
                                cache_uncached_tokens: hit.map_or(0, |h| h.uncached_tokens),
                                co_located_with_upstream: upstream_host_ip.as_deref() == Some(m.ip.as_str()),
                            }
                        }).collect();
                        let (role_balance, role_cache_skew, role_busy_ratio) =
                            scheduling.resolve_balance_for_interface(role, interface);
                        let max_skew = if cache_hints_for_role.is_some()
                            || scheduling.has_explicit_max_load_skew_for_interface(role, interface)
                        {
                            role_cache_skew
                        } else {
                            scheduling.prefix_affinity.max_load_skew
                        };
                        super::policy::LoadBalanceMeta {role:role.clone(),interface:interface.clone(),request:request_key.cloned(),session_id:session.into(),instances:replicas.values().cloned().collect(),selection_ordinal:0,requested_count:*count,candidates,now:std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs_f64(),
                            max_age_s:(scheduling.report_interval_ms as f64/100.0).max(1.0),selection_tick:estimates.tick(),
                            prefix_max_load_skew: max_skew,
                            cache_max_busy_ratio: role_busy_ratio,
                            balance: role_balance}
                    };
                    selection_diagnostic.mark("policy_snapshot_ready");
                    let selected = if spec.is_keyed() && !stateless_session {
                        if let Some(cached) = keyed_results.get(&cache_key) {
                            if save_decision {
                                note_dispatch(cached)?;
                            } else {
                                let targets = targets_for_addrs(cached);
                                if !targets.is_empty() {
                                    pending_actions.push(Arc::new(DispatchLoadCommitAction {
                                        registry: self.clone(),
                                        targets,
                                    }));
                                }
                            }
                            cached.clone()
                        } else {
                            // Keyed routing names one destination, including
                            // hot bindings. Preserve validation before Redis IO.
                            if *count != 1 {
                                return Err(DiscoveryError::Invalid("keyed selection requires count=1".into()));
                            }
                            // When cache-aware routing (`requests_kv_cache_aware`) is active
                            // together with session routing (`SessionLoadBalance`), the
                            // session-pinned endpoint has ALREADY received its sub-macro
                            // hit credit (`min(macro_page_tokens, input_len)`) in `snapshot`.
                            // Letting `policy(&snapshot)` arbitrate ensures sub-macro prompts
                            // stay warm on the session node within load guards while shedding
                            // overload or letting strictly deeper macro-page hits win.
                            let pinned_index =
                                select_valid_pinned_candidate(&snapshot, metadata.as_ref(), role);
                            let pin_meta = pinned_index
                                .and_then(|_| extract_pinned_target_for_role(metadata.as_ref(), role));
                            let pin_already_noted = pin_meta.as_ref().is_some_and(|(_, _, _, noted, _)| *noted);
                            let pin_already_committed =
                                pin_meta.as_ref().is_some_and(|(_, _, _, _, committed)| *committed);
                            let use_cache_aware_over_pin =
                                pinned_index.is_some()
                                    || (matches!(
                                        policy_name,
                                        Some(
                                            "load_balance.requests_kv_cache_aware.v1"
                                                | "load_balance.requests_kv_prefix.v1"
                                        )
                                    )
                                        && cache_hints_for_role.is_some());
                            let existing_idx = existing.as_ref().and_then(|existing_addr| {
                                snapshot.candidates.iter().position(|c| {
                                    c.target.ip == existing_addr.0
                                        && c.target.port == existing_addr.1
                                        && c.target.dp_idx == existing_addr.2
                                })
                            });
                            let session_overload_migrate = !same_gc_bound
                                && spec.is_session()
                                && scheduling.enabled
                                && existing_idx.is_some_and(|idx| {
                                    super::policy::session_binding_should_migrate(
                                        &snapshot.candidates[idx],
                                        &snapshot,
                                    )
                                });
                            let override_existing_pin =
                                !same_gc_bound && (use_cache_aware_over_pin || session_overload_migrate);
                            let selected = if let Some(existing_addr) =
                                existing.as_ref().filter(|_| !override_existing_pin)
                            {
                                let selected = vec![existing_addr.clone()];
                                if save_decision {
                                    if !same_gc_bound && current_gc_id.is_some() {
                                        state
                                            .strategy
                                            .pin_existing_gc_async(&value, &affinity_candidates, current_gc_id)
                                            .await?;
                                    }
                                    note_dispatch(&selected)?;
                                } else {
                                    let targets = targets_for_addrs(&selected);
                                    if let Some(target) = targets.first() {
                                        if let Some(action) = state.strategy.commit_existing_action(
                                            &value,
                                            &target.0,
                                            &affinity_candidates,
                                            false,
                                            current_gc_id,
                                        ) {
                                            pending_actions.push(Arc::new(FencedStrategyCommitAction {
                                                selection: selection.clone(),
                                                strategy_interface: strategy_interface.to_owned(),
                                                key_value: Some(value.clone()),
                                                inner: action,
                                            }));
                                        }
                                    }
                                    if !targets.is_empty() {
                                        pending_actions.push(Arc::new(DispatchLoadCommitAction {
                                            registry: self.clone(),
                                            targets,
                                        }));
                                    }
                                }
                                selected
                            } else {
                                let target_candidate = if let Some(index) = pinned_index {
                                    snapshot.candidates[index].target.clone()
                                } else {
                                    if session_overload_migrate {
                                        if let Some(idx) = existing_idx {
                                            if snapshot.candidates[idx].prefix_affinity_score <= 0.0 {
                                                snapshot.candidates[idx].prefix_affinity_score = 1.0;
                                            }
                                        }
                                    }
                                    selection_diagnostic.mark("policy_callback_start");
                                    let decision = std::panic::catch_unwind(
                                        std::panic::AssertUnwindSafe(|| policy(&snapshot)),
                                    )
                                    .map_err(|_| {
                                        DiscoveryError::Invalid(
                                            "Rust load balance policy panicked".into(),
                                        )
                                    })??;
                                    selection_diagnostic.mark("policy_callback_ready");
                                    snapshot.validate_decision(&decision)?;
                                    decision.target
                                };
                                let pin_matches_existing = pin_already_committed
                                    && existing.as_ref().is_some_and(|(ip, port, dp, _)| {
                                        *ip == target_candidate.ip
                                            && *port == target_candidate.port
                                            && *dp == target_candidate.dp_idx
                                    });
                                if pin_matches_existing && save_decision {
                                    let chosen = vec![(
                                        target_candidate.ip.clone(),
                                        target_candidate.port,
                                        target_candidate.dp_idx,
                                        target_candidate.ipc_path.clone(),
                                    )];
                                    if !pin_already_noted {
                                        note_dispatch(&chosen)?;
                                    }
                                    chosen
                                } else if save_decision {
                                    let prediction = if !pin_already_noted {
                                        let token = self.inner.dispatch_load.lock().map_err(|_| DiscoveryError::Poisoned)?
                                            .reserve(&target_candidate.instance_id, &target_candidate.boot_id, target_candidate.dp_idx)?;
                                        Some(DispatchPrediction { inner: self.inner.clone(), token: Some(token) })
                                    } else {
                                        None
                                    };
                                    drop(role_selection);
                                    selection_diagnostic.mark("selection_lock_released_before_assign");
                                    selection_diagnostic.mark("policy_await_start");
                                    let outcome = state
                                        .strategy
                                        .select_async(BalanceSelectionRequest {
                                            session_key: &value,
                                            count: *count,
                                            preferred: Some(&target_candidate),
                                            candidates: &affinity_candidates,
                                            force_override: override_existing_pin,
                                            save_decision: true,
                                             gc_id: current_gc_id,
                                            prompt_tokens: 0,
                                        })
                                        .await?;
                                    selection_diagnostic.mark("policy_await_returned");
                                    let selected = outcome.selected.unwrap_or_default();
                                    if let (Some(prediction), Some((ip, port, dp, _))) = (prediction, selected.first()) {
                                        let actual = affinity_candidates.iter().find(|candidate|
                                            &candidate.ip == ip && candidate.port == *port && candidate.dp_idx == *dp)
                                            .ok_or_else(|| DiscoveryError::Invalid("affinity assignment returned unknown target".into()))?;
                                        prediction.commit(actual)?;
                                        selection_diagnostic.mark("dispatch_prediction_committed");
                                    }
                                    selected
                                } else {
                                    drop(role_selection);
                                    selection_diagnostic.mark("policy_await_start");
                                    let outcome = state
                                        .strategy
                                        .select_async(BalanceSelectionRequest {
                                            session_key: &value,
                                            count: *count,
                                            preferred: Some(&target_candidate),
                                            candidates: &affinity_candidates,
                                            force_override: override_existing_pin,
                                            save_decision: false,
                                             gc_id: current_gc_id,
                                            prompt_tokens: 0,
                                        })
                                        .await?;
                                    selection_diagnostic.mark("policy_await_returned");
                                    let selected = outcome.selected.unwrap_or_default();
                                    if let Some(action) = outcome.pending_commit {
                                        pending_actions.push(Arc::new(FencedStrategyCommitAction {
                                            selection: selection.clone(),
                                            strategy_interface: strategy_interface.to_owned(),
                                            key_value: Some(value.clone()),
                                            inner: action,
                                        }));
                                    }
                                    if !pin_already_noted {
                                        let targets = targets_for_addrs(&selected);
                                        if !targets.is_empty() {
                                            pending_actions.push(Arc::new(DispatchLoadCommitAction {
                                                registry: self.clone(),
                                                targets,
                                            }));
                                        }
                                    }
                                    selected
                                }
                            };
                            keyed_results.insert(cache_key, selected.clone());
                            selected
                        }
                    } else if spec.custom_name().is_some() {
                        let pinned_index = if *count == 1 {
                            select_valid_pinned_candidate(&snapshot, metadata.as_ref(), role)
                        } else {
                            None
                        };
                        let pin_meta = pinned_index
                            .and_then(|_| extract_pinned_target_for_role(metadata.as_ref(), role));
                        let pin_already_noted =
                            pin_meta.as_ref().is_some_and(|(_, _, _, noted, _)| *noted);
                        let pin_already_committed = pin_meta
                            .as_ref()
                            .is_some_and(|(_, _, _, _, committed)| *committed);
                        if let Some(index) = pinned_index.filter(|_| pin_already_committed && save_decision) {
                            drop(role_selection);
                            let chosen = vec![slots
                                .get(index)
                                .ok_or_else(|| {
                                    DiscoveryError::Invalid("pinned target index out of bounds".into())
                                })?
                                .clone()];
                            if !pin_already_noted {
                                note_dispatch(&chosen)?;
                            }
                            chosen
                        } else {
                        let preferred_target = if let Some(index) = pinned_index {
                            Some(snapshot.candidates[index].target.clone())
                        } else if *count == 1 {
                            let decision = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                policy(&snapshot)
                            }))
                            .map_err(|_| DiscoveryError::Invalid("Rust load balance policy panicked".into()))??;
                            let index = snapshot.validate_decision(&decision)?;
                            Some(snapshot.candidates[index].target.clone())
                        } else {
                            None
                        };
                        drop(role_selection);
                        let outcome = state
                            .strategy
                            .select_async(BalanceSelectionRequest {
                                session_key: &value,
                                count: *count,
                                preferred: preferred_target.as_ref(),
                                candidates: &affinity_candidates,
                                force_override: pinned_index.is_some(),
                                save_decision,
                                gc_id: current_gc_id,
                                prompt_tokens: 0,
                            })
                            .await?;
                        let selected = outcome.selected.unwrap_or_default();
                        if save_decision {
                            if !pin_already_noted {
                                note_dispatch(&selected)?;
                            }
                        } else {
                            if let Some(action) = outcome.pending_commit {
                                pending_actions.push(Arc::new(FencedStrategyCommitAction {
                                    selection: selection.clone(),
                                    strategy_interface: strategy_interface.to_owned(),
                                    key_value: spec.is_keyed().then(|| value.clone()),
                                    inner: action,
                                }));
                            }
                            if !pin_already_noted {
                                let targets = targets_for_addrs(&selected);
                                if !targets.is_empty() {
                                    pending_actions.push(Arc::new(DispatchLoadCommitAction {
                                        registry: self.clone(),
                                        targets,
                                    }));
                                }
                            }
                        }
                        selected
                        }
                    } else {
                        let mut selected = Vec::new();
                        let pinned_index = if *count == 1 {
                            select_valid_pinned_candidate(&snapshot, metadata.as_ref(), role)
                        } else {
                            None
                        };
                        let pin_already_noted = pinned_index.is_some()
                            && extract_pinned_target_for_role(metadata.as_ref(), role)
                                .is_some_and(|(_, _, _, noted, _)| noted);
                        if let Some(index) = pinned_index {
                            selected.push(
                                slots
                                    .get(index)
                                    .ok_or_else(|| {
                                        DiscoveryError::Invalid(
                                            "pinned target index out of bounds".into(),
                                        )
                                    })?
                                    .clone(),
                            );
                        }
                        let remaining = ((*count).max(0) as usize).saturating_sub(selected.len());
                        for _ in 0..remaining {
                            selection_diagnostic.mark("policy_callback_start");
                            let decision=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||policy(&snapshot)))
                                .map_err(|_|DiscoveryError::Invalid("Rust load balance policy panicked".into()))??;
                            selection_diagnostic.mark("policy_callback_ready");
                            let index = snapshot.validate_decision(&decision)?;
                            selected.push(slots.get(index).ok_or_else(||DiscoveryError::Invalid("_interface_loadbalance selected an unknown candidate".into()))?.clone());
                            snapshot.candidates[index].pending_dispatches += 1;
                            snapshot.selection_ordinal += 1;
                            snapshot.selection_tick = snapshot.selection_tick.wrapping_add(1);
                        }
                        if !pin_already_noted {
                            if save_decision {
                                note_dispatch(&selected)?;
                            } else {
                                let targets = targets_for_addrs(&selected);
                                if !targets.is_empty() {
                                    pending_actions.push(Arc::new(DispatchLoadCommitAction {
                                        registry: self.clone(),
                                        targets,
                                    }));
                                }
                            }
                        }
                        selected
                    };
                    if let Some(sys_hash) = prefix_hash.as_deref() {
                        if let Some((ip, port, dp, _)) = selected.first() {
                            if let Some(target) = affinity_candidates.iter().find(|c| {
                                &c.ip == ip && c.port == *port && c.dp_idx == *dp
                            }) {
                                if save_decision {
                                    self.inner.prefix_affinity.record_async_in(
                                        &self.inner.pool,
                                        &self.inner.key_space,
                                        &scheduling.prefix_affinity,
                                        role,
                                        sys_hash,
                                        target,
                                    );
                                } else {
                                    pending_actions.push(Arc::new(PrefixAffinityCommitAction {
                                        registry: self.clone(),
                                        role: role.clone(),
                                        sys_prompt_hash: sys_hash.to_owned(),
                                        target: target.clone(),
                                    }));
                                }
                            }
                        }
                    }
                    selected
                } else {
                    let pinned_unscheduled = if !matches!(spec, LoadBalanceSpec::Broadcast)
                        && *count == 1
                    {
                        extract_pinned_target_for_role(metadata.as_ref(), role).and_then(
                            |(pin_inst, pin_boot, pin_dp, noted, committed)| {
                                affinity_candidates
                                    .iter()
                                    .position(|cand| {
                                        cand.instance_id == pin_inst
                                            && cand.dp_idx == pin_dp
                                            && (pin_boot.is_empty() || cand.boot_id == pin_boot)
                                    })
                                    .map(|idx| (idx, noted, committed))
                            },
                        )
                    } else {
                        None
                    };
                    let current_gc_id = request_key.map(|key| key.gc_id()).filter(|gc| !gc.is_empty());
                    if let Some((pin_idx, pin_already_noted, pin_already_committed)) =
                        pinned_unscheduled
                    {
                        let pinned_cand = &affinity_candidates[pin_idx];
                        let chosen = vec![(
                            pinned_cand.ip.clone(),
                            pinned_cand.port,
                            pinned_cand.dp_idx,
                            pinned_cand.ipc_path.clone(),
                        )];
                        if pin_already_committed && save_decision {
                            if !pin_already_noted && scheduling.enabled {
                                note_dispatch(&chosen)?;
                            }
                            chosen
                        } else if state.strategy.is_keyed() || spec.custom_name().is_some() {
                            selection_diagnostic.mark("balance_await_start");
                            let outcome = state
                                .strategy
                                .select_async(BalanceSelectionRequest {
                                    session_key: &value,
                                    count: *count,
                                    preferred: Some(pinned_cand),
                                    candidates: &affinity_candidates,
                                    force_override: true,
                                    save_decision,
                                    gc_id: current_gc_id,
                                    prompt_tokens: 0,
                                })
                                .await?;
                            selection_diagnostic.mark("balance_await_returned");
                            let selected = outcome.selected.unwrap_or(chosen);
                            if !save_decision {
                                if let Some(action) = outcome.pending_commit {
                                    pending_actions.push(Arc::new(FencedStrategyCommitAction {
                                        selection: selection.clone(),
                                        strategy_interface: strategy_interface.to_owned(),
                                        key_value: state.strategy.is_keyed().then(|| value.clone()),
                                        inner: action,
                                    }));
                                }
                            }
                            selected
                        } else {
                            if save_decision {
                                if !pin_already_noted && scheduling.enabled {
                                    note_dispatch(&chosen)?;
                                }
                            } else if !pin_already_noted && scheduling.enabled {
                                pending_actions.push(Arc::new(DispatchLoadCommitAction {
                                    registry: self.clone(),
                                    targets: vec![(pinned_cand.clone(), 0)],
                                }));
                            }
                            chosen
                        }
                    } else {
                        let _selection = if state.strategy.is_keyed() {
                            None
                        } else {
                            selection_diagnostic.mark("selection_lock_start");
                            let guard = selection.selection.lock_async().await;
                            selection_diagnostic.mark("selection_lock_acquired");
                            Some(guard)
                        };
                        selection_diagnostic.mark("balance_await_start");
                        let outcome = state
                            .strategy
                            .select_async(BalanceSelectionRequest {
                                session_key: &value,
                                count: *count,
                                preferred: None,
                                candidates: &affinity_candidates,
                                force_override: false,
                                save_decision,
                                gc_id: current_gc_id,
                                prompt_tokens: 0,
                            })
                            .await?;
                        selection_diagnostic.mark("balance_await_returned");
                        let selected = outcome.selected.unwrap_or_default();
                        if save_decision {
                            if !state.strategy.is_keyed() {
                                note_dispatch(&selected)?;
                            }
                        } else {
                            if let Some(action) = outcome.pending_commit {
                                pending_actions.push(Arc::new(FencedStrategyCommitAction {
                                    selection: selection.clone(),
                                    strategy_interface: strategy_interface.to_owned(),
                                    key_value: state.strategy.is_keyed().then(|| value.clone()),
                                    inner: action,
                                }));
                            }
                            if !state.strategy.is_keyed() && scheduling.enabled {
                                let targets = targets_for_addrs(&selected);
                                if !targets.is_empty() {
                                    pending_actions.push(Arc::new(DispatchLoadCommitAction {
                                        registry: self.clone(),
                                        targets,
                                    }));
                                }
                            }
                        }
                        selected
                    }
                };
                selection_diagnostic.mark("selection_phase_complete");
                selection_diagnostic.mark("balanced");
                trace.mark("balanced");
                let structured = selected
                    .iter()
                    .map(|(ip, port, dp, ipc)| {
                        let meta = replicas
                            .values()
                            .find(|meta| &meta.ip == ip && &meta.port == port)
                            .ok_or_else(|| {
                                DiscoveryError::Invalid(format!(
                                    "load balancer selected unknown replica {role}@{ip}:{port}"
                                ))
                            })?;
                        Ok(RoleRouteCandidate {
                            role: role.clone(),
                            instance_id: meta.instance_id.clone(),
                            boot_id: meta.boot_id.clone(),
                            ip: ip.clone(),
                            port: *port,
                            dp_idx: *dp,
                            ipc_path: ipc.clone(),
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                role_paths.insert(interface.clone(), selected);
                role_candidates.insert(interface.clone(), structured);
                selection_diagnostic.mark("candidates_ready");
            }
            paths.insert(role.clone(), role_paths);
            candidates.insert(role.clone(), role_candidates);
        }
        diagnostic.mark("routes_ready");
        Ok(RouteSelection {
            paths,
            candidates,
            pending_commit: (!save_decision).then(|| RouteDecisionCommit::new(pending_actions)),
        })
    }

    pub fn set_kv(&self, key: &str, value: &str, ttl: i64) -> bool {
        (|| {
            let mut connection = self.inner.pool.acquire()?;
            redis::cmd("SET")
                .arg(key)
                .arg(value)
                .arg("EX")
                .arg(ttl)
                .query::<()>(&mut *connection)?;
            Ok::<_, DiscoveryError>(())
        })()
        .is_ok()
    }
    pub fn get_kv(&self, key: &str) -> Option<String> {
        (|| {
            let mut connection = self.inner.pool.acquire()?;
            Ok::<_, DiscoveryError>(
                redis::cmd("GET")
                    .arg(key)
                    .query::<Option<String>>(&mut *connection)?,
            )
        })()
        .ok()
        .flatten()
    }
    pub fn batch_get_kv(&self, keys: &[String]) -> IndexMap<String, Option<String>> {
        let result = (|| {
            if keys.is_empty() {
                return Ok(Vec::new());
            }
            let mut connection = self.inner.pool.acquire()?;
            let mut pipeline = redis::pipe();
            for key in keys {
                pipeline.cmd("GET").arg(key);
            }
            Ok::<_, DiscoveryError>(pipeline.query::<Vec<Option<String>>>(&mut *connection)?)
        })()
        .unwrap_or_else(|_| vec![None; keys.len()]);
        keys.iter().cloned().zip(result).collect()
    }
    pub fn delete_kv(&self, key: &str) -> bool {
        self.batch_delete_kv(&[key.into()])
            .get(key)
            .copied()
            .unwrap_or(false)
    }
    pub fn batch_delete_kv(&self, keys: &[String]) -> IndexMap<String, bool> {
        if keys.is_empty() {
            return IndexMap::new();
        }
        let succeeded = (|| {
            let mut connection = self.inner.pool.acquire()?;
            redis::cmd("DEL").arg(keys).query::<()>(&mut *connection)?;
            Ok::<_, DiscoveryError>(())
        })()
        .is_ok();
        keys.iter().cloned().map(|key| (key, succeeded)).collect()
    }
    pub fn scan_kv_by_prefix(&self, prefix: &str, count: usize) -> Vec<String> {
        (|| {
            let mut connection = self.inner.pool.acquire()?;
            scan(&mut connection, &format!("{prefix}*"), count)
        })()
        .unwrap_or_default()
    }
    pub fn get_kv_by_prefix(&self, prefix: &str, count: usize) -> IndexMap<String, Option<String>> {
        let keys = self.scan_kv_by_prefix(prefix, count);
        if keys.is_empty() {
            return IndexMap::new();
        }
        let result = (|| {
            let mut connection = self.inner.pool.acquire()?;
            let mut pipeline = redis::pipe();
            for key in &keys {
                pipeline.cmd("GET").arg(key);
            }
            Ok::<_, DiscoveryError>(pipeline.query::<Vec<Option<String>>>(&mut *connection)?)
        })();
        result
            .map(|values| keys.into_iter().zip(values).collect())
            .unwrap_or_default()
    }
    pub fn list_append(&self, key: &str, value: &ListElement, ttl: i64) -> bool {
        (|| {
            let encoded = encode_element(value)?;
            let mut connection = self.inner.pool.acquire()?;
            redis::pipe()
                .cmd("RPUSH")
                .arg(key)
                .arg(encoded)
                .ignore()
                .cmd("EXPIRE")
                .arg(key)
                .arg(ttl)
                .ignore()
                .query::<()>(&mut *connection)?;
            Ok::<_, DiscoveryError>(())
        })()
        .is_ok()
    }
    pub fn list_set(&self, key: &str, values: &[ListElement], ttl: i64) -> bool {
        (|| {
            let encoded = values
                .iter()
                .map(encode_element)
                .collect::<Result<Vec<_>>>()?;
            let mut connection = self.inner.pool.acquire()?;
            let mut pipeline = redis::pipe();
            pipeline.cmd("DEL").arg(key).ignore();
            if !encoded.is_empty() {
                pipeline
                    .cmd("RPUSH")
                    .arg(key)
                    .arg(encoded)
                    .ignore()
                    .cmd("EXPIRE")
                    .arg(key)
                    .arg(ttl)
                    .ignore();
            }
            pipeline.query::<()>(&mut *connection)?;
            Ok::<_, DiscoveryError>(())
        })()
        .is_ok()
    }
    pub fn list_get(
        &self,
        key: &str,
        start: i64,
        end: i64,
        value_type: ListValueType,
    ) -> Option<Vec<ListElement>> {
        self.batch_list_get(&[key.into()], start, end, value_type)
            .shift_remove(key)
            .flatten()
    }
    pub fn list_len(&self, key: &str) -> Option<u64> {
        (|| {
            let mut connection = self.inner.pool.acquire()?;
            Ok::<_, DiscoveryError>(redis::cmd("LLEN").arg(key).query(&mut *connection)?)
        })()
        .ok()
    }
    pub fn batch_list_get(
        &self,
        keys: &[String],
        start: i64,
        end: i64,
        value_type: ListValueType,
    ) -> IndexMap<String, Option<Vec<ListElement>>> {
        if keys.is_empty() {
            return IndexMap::new();
        }
        let result = (|| {
            let mut connection = self.inner.pool.acquire()?;
            let mut pipeline = redis::pipe();
            for key in keys {
                pipeline.cmd("LRANGE").arg(key).arg(start).arg(end);
            }
            let raw: Vec<Vec<String>> = pipeline.query(&mut *connection)?;
            raw.into_iter()
                .map(|values| {
                    values
                        .iter()
                        .map(|value| decode_element(value, value_type))
                        .collect()
                })
                .collect::<Result<Vec<Vec<_>>>>()
        })();
        match result {
            Ok(values) => keys
                .iter()
                .cloned()
                .zip(values.into_iter().map(Some))
                .collect(),
            Err(_) => keys.iter().cloned().map(|key| (key, None)).collect(),
        }
    }
}

const HEARTBEAT: &str = r#"
local prev = redis.call('HMGET', KEYS[1], 'ip', 'port', 'dp_size', 'node_world_size', 'node_rank', 'status', 'ipc_path', 'boot_id', 'load', 'memory_manager', 'load_policy', 'deployment')
local changed = false
if ARGV[21]~='' then
  local previous=redis.call('HGET',KEYS[5],'declaration')
  if previous and previous~=ARGV[21] then return redis.error_reply('deployment roster changed') end
  local member=cjson.decode(ARGV[22])
  local previous_member=redis.call('HGET',KEYS[5],'member:'..member.member)
  if previous_member and cjson.decode(previous_member).boot~=ARGV[17] then return redis.error_reply('deployment member incarnation changed without group restart') end
  if not previous or not previous_member then changed = true end
  redis.call('HSET',KEYS[5],'declaration',ARGV[21],'member:'..member.member,cjson.encode({key=KEYS[1],boot=ARGV[17]}))
  redis.call('EXPIRE',KEYS[5],ARGV[12])
  redis.call('HSET',KEYS[1],'deployment',ARGV[22])
  if (prev[12] or '') ~= ARGV[22] then changed = true end
else
  if prev[12] then changed = true end
  redis.call('HDEL',KEYS[1],'deployment')
end
local previous_load = prev[9]
local same_boot = (prev[8] or '') == ARGV[17]
local next_status = ARGV[9]
if same_boot and prev[6] == 'draining' and (next_status == 'healthy' or next_status == 'initializing') then
  next_status = 'draining'
end
if (prev[1] or '') ~= ARGV[1] or (prev[2] or '') ~= ARGV[2] or (prev[3] or '') ~= ARGV[6]
  or (prev[4] or '') ~= ARGV[7] or (prev[5] or '') ~= ARGV[8] or (prev[6] or '') ~= next_status
  or (prev[7] or '') ~= ARGV[10] or (prev[8] or '') ~= ARGV[17]
  or (prev[10] or '') ~= ARGV[19] or (prev[11] or '') ~= ARGV[20] then
  changed = true
end
redis.call('HSET', KEYS[1], 'ip', ARGV[1], 'port', ARGV[2], 'heartbeat_ts', ARGV[3], 'name', ARGV[4], 'instance_id', ARGV[5], 'dp_size', ARGV[6], 'node_world_size', ARGV[7], 'node_rank', ARGV[8], 'status', next_status)
if ARGV[18] ~= '' then
  if not same_boot or previous_load ~= ARGV[18] then
    local incoming = cjson.decode(ARGV[18])
    local previous_ok, previous = pcall(cjson.decode, previous_load or '')
    if not same_boot or not previous_ok or incoming.sequence >= previous.sequence then
      redis.call('HSET', KEYS[1], 'load', ARGV[18])
      changed = true
    end
  end
elseif not same_boot then
  if previous_load then changed = true end
  redis.call('HDEL', KEYS[1], 'load')
end
if ARGV[20] ~= '' then redis.call('HSET', KEYS[1], 'load_policy', ARGV[20]) else redis.call('HDEL', KEYS[1], 'load_policy') end
if ARGV[19] ~= '' then redis.call('HSET', KEYS[1], 'memory_manager', ARGV[19]) else redis.call('HDEL', KEYS[1], 'memory_manager') end
if ARGV[17] ~= '' then redis.call('HSET', KEYS[1], 'boot_id', ARGV[17]) else redis.call('HDEL', KEYS[1], 'boot_id') end
if ARGV[10] ~= '' then redis.call('HSET', KEYS[1], 'ipc_path', ARGV[10]) else redis.call('HDEL', KEYS[1], 'ipc_path') end
if ARGV[23] ~= '' then redis.call('HSET', KEYS[1], 'service_version', ARGV[23]) else redis.call('HDEL', KEYS[1], 'service_version') end
redis.call('EXPIRE', KEYS[1], ARGV[11])
if redis.call('SADD', KEYS[2], KEYS[1]) == 1 then changed = true end
redis.call('EXPIRE', KEYS[2], ARGV[12])
if redis.call('SADD', KEYS[6], ARGV[4]) == 1 then changed = true end
redis.call('EXPIRE', KEYS[6], ARGV[12])
if ARGV[16] == '1' then redis.call('SADD', KEYS[4], ARGV[5]); redis.call('EXPIRE', KEYS[4], ARGV[15]) end
if ARGV[13] ~= '' then redis.call('HSET', KEYS[3], 'mm_port', ARGV[13]) else redis.call('HDEL', KEYS[3], 'mm_port') end
if ARGV[14] ~= '' then redis.call('HSET', KEYS[3], 'mm_ipc_path', ARGV[14]) else redis.call('HDEL', KEYS[3], 'mm_ipc_path') end
if ARGV[13] ~= '' or ARGV[14] ~= '' then redis.call('EXPIRE', KEYS[3], ARGV[11]) end
if changed or redis.call('EXISTS', KEYS[7]) == 0 then redis.call('INCR', KEYS[7]) end
return 1
"#;
fn heartbeat(inner: &Inner, connection: &mut redis::Connection) -> Result<()> {
    let config = &inner.config;
    let ks = &inner.key_space;
    let role = inner
        .current
        .lock()
        .map_err(|_| DiscoveryError::Poisoned)?
        .clone();
    let now = timestamp();
    static HEARTBEAT_SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
    HEARTBEAT_SCRIPT
        .get_or_init(|| redis::Script::new(HEARTBEAT))
        .key(ks.role_key(&config.role_name, &config.ip, config.port))
        .key(ks.role_index(&config.role_name))
        .key(ks.mm_map(&config.ip, config.port))
        .key(ks.role_all_index(&config.role_name))
        .key(config.deployment.as_ref().map(|r|super::deployment::key_in(ks, &r.declaration.generation)).unwrap_or_else(||ks.role_key(&config.role_name,&config.ip,config.port)))
        .key(ks.role_names())
        .key(ks.topology_rev())
        .arg(&config.ip)
        .arg(config.port)
        .arg(now)
        .arg(&config.role_name)
        .arg(format!("{}:{}", config.ip, config.port))
        .arg(role.dp_size)
        .arg(config.node_world_size)
        .arg(config.node_rank)
        .arg(inner.effective_status(&role.status))
        .arg(config.ipc_path.as_deref().unwrap_or(""))
        .arg(inner.role_key_ttl)
        .arg(inner.role_key_ttl * 2)
        .arg(
            config
                .memory_manager_port
                .filter(|port| *port != 0)
                .map(|port| port.to_string())
                .unwrap_or_default(),
        )
        .arg(config.memory_manager_ipc_path.as_deref().unwrap_or(""))
        .arg(365 * 24 * 3600)
        .arg(if config.register_all_index { "1" } else { "0" })
        .arg(&config.boot_id)
        .arg(role.load.as_ref().map(serde_json::to_string).transpose().map_err(|e|DiscoveryError::Invalid(e.to_string()))?.unwrap_or_default())
        .arg(role.memory_manager.as_ref().map(serde_json::to_string).transpose().map_err(|e|DiscoveryError::Invalid(e.to_string()))?.unwrap_or_default())
        .arg(role.load_policy.as_deref().unwrap_or(""))
        .arg(config.deployment.as_ref().map(|r|serde_json::to_string(&r.declaration)).transpose().map_err(|e|DiscoveryError::Invalid(e.to_string()))?.unwrap_or_default())
        .arg(role.deployment.as_ref().map(serde_json::to_string).transpose().map_err(|e|DiscoveryError::Invalid(e.to_string()))?.unwrap_or_default())
        .arg(config.service_version.map(|v| v.to_string()).unwrap_or_default())
        .invoke::<i64>(connection)?;
    inner
        .current
        .lock()
        .map_err(|_| DiscoveryError::Poisoned)?
        .heartbeat_ts = Some(now);
    Ok(())
}
fn load_role(
    inner: &Inner,
    connection: &mut redis::Connection,
    role: &str,
    filter_unhealthy: bool,
) -> Result<IndexMap<String, RoleMeta>> {
    let trace = crate::observability::probes::RouteProbe::new("redis_load_role");
    let index = inner.key_space.role_index(role);
    let keys: Vec<String> = redis::cmd("SMEMBERS")
        .arg(&index)
        .query(connection)?;
    trace.mark("index_loaded");
    if keys.is_empty() {
        return Ok(IndexMap::new());
    }
    let now = timestamp();
    let mut pipeline = redis::pipe();
    for key in &keys {
        pipeline.cmd("HGETALL").arg(key);
    }
    let snapshots: Vec<Vec<(String, String)>> = pipeline.query(connection)?;
    let (replicas,stale)=decode_role_snapshots(inner,role,filter_unhealthy,now,keys,snapshots)?;
    if !stale.is_empty() {
        let mut cleanup = redis::pipe();
        cleanup
            .cmd("SREM")
            .arg(&index)
            .arg(stale)
            .ignore()
            .cmd("INCR")
            .arg(inner.key_space.topology_rev())
            .ignore();
        cleanup.query::<()>(connection)?;
    }
    Ok(replicas)
}
fn decode_role_snapshots(inner:&Inner,role:&str,filter_unhealthy:bool,now:f64,
    keys:Vec<String>,snapshots:Vec<Vec<(String,String)>>)->Result<(IndexMap<String,RoleMeta>,Vec<String>)> {
    let mut replicas = IndexMap::new();
    let mut stale = Vec::new();
    for (key, data) in keys.into_iter().zip(snapshots) {
        if data.is_empty() {
            stale.push(key);
            continue;
        }
        let meta = RoleMeta::from_hash(&data.into_iter().collect(), role)?;
        if filter_unhealthy && !meta.is_healthy(now, inner.healthy_timeout) {
            stale.push(key);
            continue;
        }
        replicas.insert(meta.instance_id.clone(), meta);
    }
    Ok((replicas,stale))
}

fn load_all_roles(
    inner: &Inner,
    connection: &mut redis::Connection,
    filter_unhealthy: bool,
) -> Result<RoleInventory> {
    // Prefer O(R) SMEMBERS on omni:role_names instead of O(N) full-keyspace SCAN
    // over tens of thousands of Data Flow KV page keys. Fall back to SCAN only
    // if omni:role_names is absent (e.g. legacy fixtures seeding role_index directly).
    const BATCH: usize = crate::hyperparams::discovery::REGISTRY_PIPELINE_BATCH;
    let ks = &inner.key_space;
    let index_prefix = ks.role_index_prefix();
    let known_roles: Vec<String> = redis::cmd("SMEMBERS").arg(ks.role_names()).query(connection)?;
    let keys: Vec<String> = if !known_roles.is_empty() {
        known_roles.into_iter().map(|role| ks.role_index(&role)).collect()
    } else {
        scan(connection, &ks.role_index_pattern(), 200)?
    };
    let keys: indexmap::IndexSet<_> = keys.into_iter().collect();
    let keys: Vec<_> = keys.into_iter().collect();
    let mut roles = IndexMap::new();
    for batch in keys.chunks(BATCH) {
        let mut indexes = redis::pipe();
        for key in batch {
            indexes.cmd("SMEMBERS").arg(key);
        }
        let members: Vec<Vec<String>> = indexes.query(connection)?;
        let now = timestamp();
        let record_keys: Vec<_> = members.iter().flatten().collect();
        let mut records = Vec::<Vec<(String,String)>>::with_capacity(record_keys.len());
        for chunk in record_keys.chunks(BATCH) {
            let mut hashes = redis::pipe();
            for key in chunk {
                hashes.cmd("HGETALL").arg(key);
            }
            records.extend(hashes.query::<Vec<Vec<(String,String)>>>(connection)?);
        }
        let mut records = records.into_iter();
        let mut cleanup = redis::pipe();
        let mut has_cleanup = false;
        for (index, members) in batch.iter().zip(members) {
            let role = index.strip_prefix(&index_prefix).unwrap();
            let snapshots = records.by_ref().take(members.len()).collect();
            let (replicas, stale) =
                decode_role_snapshots(inner, role, filter_unhealthy, now, members, snapshots)?;
            if !replicas.is_empty() {
                roles.insert(role.into(), replicas);
            }
            if !stale.is_empty() {
                cleanup.cmd("SREM").arg(index).arg(stale).ignore();
                has_cleanup = true;
            }
        }
        if has_cleanup {
            cleanup.cmd("INCR").arg(ks.topology_rev()).ignore();
            cleanup.query::<()>(connection)?;
        }
    }
    Ok(roles)
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;
    #[test]
    fn dispatch_heartbeat_accepts_bounded_clock_skew_but_not_expired_or_invalid_stamps() {
        let registry = ServiceRegistry::new(RegistryConfig::new(
            "r", "127.0.0.1", 1, 1, "redis://127.0.0.1:9/",
        )).unwrap();
        let timeout = registry.inner.healthy_timeout;
        for (offset, expected) in [
            (timeout / 2.0, true), (-timeout / 2.0, true),
            (timeout * 2.0, false), (-timeout * 2.0, false),
            (f64::NAN, false), (f64::INFINITY, false),
        ] {
            let mut meta = registry.inner.current.lock().unwrap().clone();
            meta.status = "healthy".into();
            meta.heartbeat_ts = Some(timestamp() + offset);
            let selected = omni_native_runtime::task::block_on(
                registry.filter_dispatch_candidates(IndexMap::from([(meta.instance_id.clone(), meta)])),
            ).unwrap();
            assert_eq!(!selected.is_empty(), expected, "heartbeat clock offset {offset}");
        }
    }
    #[test]
    fn expired_cached_heartbeat_requires_authoritative_refresh() {
        let mut config = RegistryConfig::new("r", "127.0.0.1", 1, 1, "redis://127.0.0.1:9/");
        config.query_interval = 0.1;
        let registry = ServiceRegistry::new(config).unwrap();
        let mut meta = registry.inner.current.lock().unwrap().clone();
        meta.heartbeat_ts = Some(timestamp() - registry.inner.healthy_timeout - 1.0);
        registry.inner.cache.write().unwrap().insert("r".into(),
            IndexMap::from([(meta.instance_id.clone(),meta)]));
        // No live Redis exists: returning Ok would incorrectly reuse stale
        // health after the background refresh stopped.
        assert!(registry.get_roles_by_name("r").is_err());
        assert!(omni_native_runtime::task::block_on(
            registry.get_selected_roles_async(["r"])).is_err());
    }

    #[test]
    fn selected_inventory_reuses_healthy_cache_and_empty_selection_needs_no_io() {
        let mut config = RegistryConfig::new("r", "127.0.0.1", 1, 1, "redis://127.0.0.1:9/");
        config.query_interval = 0.1;
        let registry = ServiceRegistry::new(config).unwrap();
        let mut meta = registry.inner.current.lock().unwrap().clone();
        meta.heartbeat_ts = Some(timestamp());
        registry.inner.cache.write().unwrap().insert("r".into(),
            IndexMap::from([(meta.instance_id.clone(), meta)]));
        let selected = omni_native_runtime::task::block_on(
            registry.get_selected_roles_async(["r", "r"])).unwrap();
        assert_eq!(selected.len(), 1);
        assert_eq!(selected["r"].len(), 1);
        assert!(omni_native_runtime::task::block_on(
            registry.get_selected_roles_async(std::iter::empty::<&str>())).unwrap().is_empty());
    }

    #[test]
    fn concurrent_last_clone_drops_stop_the_actual_background_workers() {
        let registry = ServiceRegistry::new(RegistryConfig::new(
            "r",
            "127.0.0.1",
            1,
            1,
            "redis://127.0.0.1:9/",
        ))
        .unwrap();
        let inner = Arc::downgrade(&registry.inner);
        registry.start().unwrap();
        let other = registry.clone();
        let barrier = Arc::new(std::sync::Barrier::new(2));
        std::thread::scope(|scope| {
            for owner in [registry, other] {
                let barrier = barrier.clone();
                scope.spawn(move || {
                    barrier.wait();
                    drop(owner);
                });
            }
        });
        assert!(
            inner.upgrade().is_none(),
            "heartbeat worker retained the retired registry"
        );
    }
}

fn decode_mm_snapshots(addresses: &[(String, i64)], snapshots: Vec<Vec<(String, String)>>) -> Result<IndexMap<(String, i64), (Option<i64>, Option<String>)>> {
        let mut result = IndexMap::new();
        for (address, data) in addresses.iter().zip(snapshots) {
            let data: IndexMap<_, _> = data.into_iter().collect();
            let port = data
                .get("mm_port")
                .filter(|value| !value.is_empty())
                .map(|value| {
                    value
                        .trim()
                        .parse::<i64>()
                        .map_err(|_| DiscoveryError::Invalid("invalid mm_port".into()))
                })
                .transpose()?;
            let ipc = data
                .get("mm_ipc_path")
                .filter(|value| !value.is_empty())
                .cloned();
            result.insert(address.clone(), (port, ipc));
        }
        Ok(result)
}

// Business transactions remain atomic even when sent with other requests.
const REGISTER_GRAPH:&str=r#"
-- Preserve MULTI/EXEC runtime-error semantics: execute all commands, then
-- report the first error. No replay and no partial-success acknowledgement.
local failure=nil
local function run(...)
  local result=redis.pcall(...)
  if type(result)=='table' and result.err and not failure then failure=result end
end
run('DEL',KEYS[1])
run('HSET',KEYS[2],'__graph__',ARGV[1])
run('EXPIRE',KEYS[2],ARGV[3])
run('SADD',KEYS[3],ARGV[2])
run('EXPIRE',KEYS[3],ARGV[3])
return failure or 1
"#;
const REGISTER_GRAPH_BATCH:&str=r#"
local n = #KEYS / 3
local out = {}
for i = 1, n do
  local k = (i - 1) * 3
  local a = (i - 1) * 3
  local failure = nil
  local function run(...)
    local result = redis.pcall(...)
    if type(result) == 'table' and result.err and not failure then failure = result.err end
  end
  run('DEL', KEYS[k + 1])
  run('HSET', KEYS[k + 2], '__graph__', ARGV[a + 1])
  run('EXPIRE', KEYS[k + 2], ARGV[a + 3])
  run('SADD', KEYS[k + 3], ARGV[a + 2])
  run('EXPIRE', KEYS[k + 3], ARGV[a + 3])
  out[i] = failure or false
end
return out
"#;
const REMOVE_GRAPH:&str=r#"
local first=redis.pcall('DEL',KEYS[1])
local second=redis.pcall('SREM',KEYS[2],ARGV[1])
if type(first)=='table' and first.err then return first end
return second
"#;
const REMOVE_GRAPH_BATCH:&str=r#"
local n = #KEYS / 2
local out = {}
for i = 1, n do
  local k = (i - 1) * 2
  local first = redis.pcall('DEL', KEYS[k + 1])
  local second = redis.pcall('SREM', KEYS[k + 2], ARGV[i])
  if type(first) == 'table' and first.err then
    out[i] = first.err
  elseif type(second) == 'table' and second.err then
    out[i] = second.err
  else
    out[i] = false
  end
end
return out
"#;

const MARK_GRAPHS:&str=r#"
local failure=nil
for _,key in ipairs(KEYS) do
  local result=redis.pcall('SET',key,'1','EX',ARGV[1])
  if type(result)=='table' and result.err and not failure then failure=result end
end
return failure or 1
"#;
fn refresh_readiness(inner:&Inner,inventory:&RoleInventory,connection:&mut redis::Connection)->Result<()> {
    if inner.config.query_interval<=0.0 {return Ok(());}
    let generations=inventory.values().flat_map(|rows|rows.values()).filter_map(|m|m.deployment.as_ref().map(|r|r.generation.clone())).collect::<BTreeSet<_>>();
    if generations.is_empty() {
        *inner.readiness.lock().map_err(|_|DiscoveryError::Poisoned)?=HashMap::new();
        return Ok(());
    }
    let started=std::time::Instant::now();let socket_generation=inner.pool.generation();
    static READY_SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
    let script = READY_SCRIPT.get_or_init(|| redis::Script::new(super::deployment::READY));
    let hash = script.get_hash();
    let build_pipe = || {
        let mut pipeline = redis::pipe();
        for generation in &generations {
            pipeline
                .cmd("EVALSHA")
                .arg(hash)
                .arg(1)
                .arg(super::deployment::key_in(&inner.key_space, generation))
                .arg(inner.healthy_timeout)
                .arg("snapshot");
        }
        pipeline
    };
    let values: Vec<redis::Value> = match build_pipe().query(connection) {
        Ok(values) => values,
        Err(err) if err.kind() == redis::ErrorKind::NoScriptError => {
            let _: String = redis::cmd("SCRIPT")
                .arg("LOAD")
                .arg(super::deployment::READY)
                .query(connection)?;
            build_pipe().query(connection)?
        }
        Err(err) => return Err(err.into()),
    };
    if values.len()!=generations.len() {return Err(DiscoveryError::Invalid("readiness reply coverage".into()));}
    let mut cache=HashMap::new();
    for (generation,value) in generations.into_iter().zip(values) {
        cache.insert(generation,(socket_generation,super::deployment::Observation::decode(value,started)?));
    }
    *inner.readiness.lock().map_err(|_|DiscoveryError::Poisoned)?=cache;
    Ok(())
}

// A bounded control-plane refresh cadence; explicit disabling remains supported.
// Existing faster configured refresh rates are preserved.
fn readiness_interval(inner:&Inner)->f64 {inner.config.query_interval.min(0.05)}

const GET_GRAPH_CALLS:&str=r#"
local ids
if ARGV[2]=='1' then ids={ARGV[3]} else ids=redis.call('SMEMBERS',KEYS[1]) end
local active={}
local stale={}
for _,id in ipairs(ids) do
  if redis.call('HEXISTS',ARGV[1]..id,'__graph__')==1 then active[#active+1]=id else stale[#stale+1]=id end
end
-- Repair only after every read succeeded, and before another writer can run.
for _,id in ipairs(stale) do redis.call('SREM',KEYS[1],id) end
return active
"#;

#[cfg(test)]
#[path = "routing_contention_benchmark.rs"]
mod routing_contention_benchmark;

#[cfg(test)]
mod routing_coordination_tests {
    use super::*;
    #[test]
    fn cancel_ordering_covers_legacy_key_aliases() {
        let ks = crate::discovery::KeySpace::default();
        assert_eq!(ks.cancel_gc("a:b","c"),ks.cancel_gc("a","b:c"));
        assert_eq!(cancel_ordering_key("a:b"),cancel_ordering_key("a"));
        assert_eq!(cancel_ordering_key("a:b:c"),cancel_ordering_key("a"));
        assert_ne!(cancel_ordering_key("a"),cancel_ordering_key("ab"));
    }


    #[test]
    fn physical_affinity_namespace_and_value_share_only_their_own_gate() {
        let role = RoutingCoordination::default();
        let first = role.affinity_gate("input:key", "value").unwrap();
        let same = role.affinity_gate("input:key", "value").unwrap();
        assert!(Arc::ptr_eq(&first, &same), "interfaces with the same physical key must serialize");
        let other_value = role.affinity_gate("input:key", "other").unwrap();
        let other_namespace = role.affinity_gate("route:key", "value").unwrap();
        let guard = first.lock();
        assert!(same.try_lock().is_none());
        assert!(other_value.try_lock().is_some());
        assert!(other_namespace.try_lock().is_some());
        drop(guard);
        assert!(same.try_lock().is_some());
    }

    #[test]
    fn affinity_cleanup_reclaims_dead_entries_and_preserves_live_waiter_identity() {
        let role = RoutingCoordination::default();
        let live = role.affinity_gate("", "live").unwrap();
        for index in 0..2048 {
            drop(role.affinity_gate("", &format!("discarded-{index}")).unwrap());
        }
        let same = role.affinity_gate("", "live").unwrap();
        assert!(Arc::ptr_eq(&live, &same));
        assert!(role.affinity.lock().unwrap().gates.len() <= 1024,
            "dead physical keys must not accumulate without periodic reclamation");
        let weak = Arc::downgrade(&live);
        drop(live);
        drop(same);
        assert!(weak.upgrade().is_none(), "the registry must not retain idle gate owners");
    }

    #[test]
    fn extracts_pinned_targets_and_active_parameter_roles_from_hints() {
        let meta = json!({
            "inputs": {
                "cache_affinity_hints": {
                    "pinned_targets": {
                        "llm_prefill_long": {
                            "instance_id": "long-1",
                            "boot_id": "boot-long-1",
                            "dp_idx": 0
                        },
                        "llm": {
                            "instance_id": "dec-2",
                            "boot_id": "boot-dec-2",
                            "dp_idx": 1
                        }
                    },
                    "active_parameter_roles": {
                        "kv_cache": ["llm_prefill_long", "llm"]
                    }
                }
            }
        });
        let pinned = extract_pinned_targets_map(Some(&meta)).expect("pinned map");
        assert_eq!(pinned.get("llm_prefill_long"), Some(&("long-1".into(), "boot-long-1".into(), 0)));
        assert_eq!(pinned.get("llm"), Some(&("dec-2".into(), "boot-dec-2".into(), 1)));
        assert_eq!(
            extract_pinned_target_for_role(Some(&meta), "llm"),
            Some(("dec-2".into(), "boot-dec-2".into(), 1, false, false))
        );
        let active = extract_active_parameter_roles(Some(&meta), "model_root:kv_cache")
            .expect("active roles");
        assert!(active.contains("llm_prefill_long"));
        assert!(active.contains("llm"));
        assert!(!active.contains("llm_prefill"));
    }

    #[test]
    fn extracts_explicit_per_role_upstream_and_downstream_subscriptions() {
        let meta = json!({
            "cache_affinity_hints": {
                "parameter_subscriptions": {
                    "kv_cache": {
                        "llm_prefill_long": {
                            "upstream": [],
                            "downstream": [
                                {"role": "llm", "instance_id": "dec-2", "boot_id": "b-dec-2", "dp_idx": 0}
                            ],
                            "peers": []
                        },
                        "llm": {
                            "upstream": [
                                {"role": "llm_prefill_long", "instance_id": "long-1", "boot_id": "b-long-1", "dp_idx": 0}
                            ],
                            "downstream": [],
                            "peers": []
                        }
                    }
                }
            }
        });
        let prod = extract_explicit_role_subscriptions(Some(&meta), "kv_cache", "llm_prefill_long")
            .expect("producer subscriptions");
        assert!(prod.upstream.is_empty());
        assert_eq!(prod.downstream.len(), 1);
        assert_eq!(prod.downstream[0].role, "llm");
        assert_eq!(prod.downstream[0].instance_id.as_deref(), Some("dec-2"));

        let dec = extract_explicit_role_subscriptions(Some(&meta), "model_root:kv_cache", "llm")
            .expect("decode subscriptions");
        assert!(dec.downstream.is_empty());
        assert_eq!(dec.upstream.len(), 1);
        assert_eq!(dec.upstream[0].role, "llm_prefill_long");
        assert_eq!(dec.upstream[0].instance_id.as_deref(), Some("long-1"));
        assert!(extract_explicit_role_subscriptions(Some(&meta), "kv_cache", "llm_prefill").is_none());

        let feedback_meta = json!({
            "cache_affinity_hints": {
                "parameter_subscriptions": {
                    "kv_cache": {
                        "llm_prefill_long": {
                            "upstream": [{
                                "role": "llm_prefill",
                                "instance_id": "short-1",
                                "boot_id": "b-short-1",
                                "ip": "10.9.0.1",
                                "port": 21001,
                                "dp_idx": 0,
                                "placement": "below_l1"
                            }],
                            "downstream": [{
                                "role": "llm",
                                "instance_id": "dec-2",
                                "boot_id": "b-dec-2",
                                "ip": "10.9.0.3",
                                "port": 21003,
                                "dp_idx": 0
                            }],
                            "peers": []
                        }
                    }
                }
            }
        });
        let fb = extract_explicit_role_subscriptions(
            Some(&feedback_meta),
            "model_root:kv_cache",
            "llm_prefill_long",
        )
        .expect("feedback subscriptions");
        assert_eq!(fb.upstream.len(), 1);
        assert_eq!(fb.upstream[0].role, "llm_prefill");
        assert_eq!(fb.upstream[0].instance_id.as_deref(), Some("short-1"));
        assert_eq!(fb.upstream[0].ip.as_deref(), Some("10.9.0.1"));
        assert_eq!(fb.upstream[0].port, Some(21001));
        assert_eq!(fb.upstream[0].placement.as_deref(), Some("below_l1"));
        assert_eq!(fb.downstream.len(), 1);
        assert_eq!(fb.downstream[0].ip.as_deref(), Some("10.9.0.3"));
    }

    #[test]
    fn select_valid_pinned_candidate_respects_busy_ratio_and_boot_id() {
        use super::super::load::{BalancePolicyConfig, DpLoad, LoadReport};
        use super::super::policy::{CandidateLoad, LoadBalanceMeta};
        let mk_meta = |inst: &str, boot: &str, running: usize, max_run: i64| -> RoleMeta {
            let mut dp = BTreeMap::new();
            dp.insert("0".into(), DpLoad { running_requests: running, resources: Value::Null });
            let mut meta: RoleMeta = serde_json::from_value(json!({
                "name": "llm_prefill",
                "ip": "10.0.0.1",
                "port": 10001,
                "instance_id": inst,
                "dp_size": 1,
                "boot_id": boot,
            }))
            .unwrap();
            meta.load = Some(LoadReport {
                sequence: 1,
                sampled_at: 100.0,
                running_requests: running,
                max_running_requests: max_run,
                queued_requests: 0,
                waiting_downstream: 0,
                metrics: BTreeMap::new(),
                interface_metrics: BTreeMap::new(),
                interface_digests: BTreeMap::new(),
                dp,
            });
            meta
        };
        let cand_a = CandidateLoad {
            target: RoleRouteCandidate {
                role: "llm_prefill".into(),
                instance_id: "p0".into(),
                boot_id: "b0".into(),
                ip: "10.0.0.1".into(),
                port: 10001,
                dp_idx: 0,
                ipc_path: None,
            },
            instance_index: 0,
            pending_dispatches: 0,
            pending_uncached_tokens: 0,
            prefix_affinity_score: 0.0,
            cache_matched_tokens: 0,
            cache_device_tokens: 0,
            cache_host_tokens: 0,
            cache_uncached_tokens: 0,
            co_located_with_upstream: false,
        };
        let cand_b = CandidateLoad {
            target: RoleRouteCandidate {
                role: "llm_prefill".into(),
                instance_id: "p1".into(),
                boot_id: "b1".into(),
                ip: "10.0.0.2".into(),
                port: 10002,
                dp_idx: 0,
                ipc_path: None,
            },
            instance_index: 1,
            pending_dispatches: 0,
            pending_uncached_tokens: 0,
            prefix_affinity_score: 0.0,
            cache_matched_tokens: 0,
            cache_device_tokens: 0,
            cache_host_tokens: 0,
            cache_uncached_tokens: 0,
            co_located_with_upstream: false,
        };
        let snapshot = LoadBalanceMeta {
            role: "llm_prefill".into(),
            interface: "generate".into(),
            request: None,
            session_id: "s1".into(),
            instances: vec![mk_meta("p0", "b0", 2, 10), mk_meta("p1", "b1", 9, 10)],
            candidates: vec![cand_a, cand_b],
            now: 100.0,
            max_age_s: 30.0,
            selection_tick: 1,
            selection_ordinal: 0,
            requested_count: 1,
            prefix_max_load_skew: 4,
            cache_max_busy_ratio: 0.85,
            balance: BalancePolicyConfig::default(),
        };
        let ok_pin = json!({
            "cache_affinity_hints": {
                "pinned_targets": {"llm_prefill": {"instance_id": "p0", "boot_id": "b0", "dp_idx": 0}}
            }
        });
        assert_eq!(select_valid_pinned_candidate(&snapshot, Some(&ok_pin), "llm_prefill"), Some(0));

        let stale_boot = json!({
            "cache_affinity_hints": {
                "pinned_targets": {"llm_prefill": {"instance_id": "p0", "boot_id": "old-boot", "dp_idx": 0}}
            }
        });
        assert_eq!(select_valid_pinned_candidate(&snapshot, Some(&stale_boot), "llm_prefill"), None);

        let overloaded_pin = json!({
            "cache_affinity_hints": {
                "pinned_targets": {"llm_prefill": {"instance_id": "p1", "boot_id": "b1", "dp_idx": 0}}
            }
        });
        assert_eq!(select_valid_pinned_candidate(&snapshot, Some(&overloaded_pin), "llm_prefill"), None);

        let strict_overloaded_pin = json!({
            "cache_affinity_hints": {
                "pinned_targets": {"llm_prefill": {"instance_id": "p1", "boot_id": "b1", "dp_idx": 0, "strict": true}}
            }
        });
        assert_eq!(select_valid_pinned_candidate(&snapshot, Some(&strict_overloaded_pin), "llm_prefill"), Some(1));

        let mut kv_snapshot = snapshot;
        kv_snapshot.instances[0]
            .load
            .as_mut()
            .unwrap()
            .dp
            .get_mut("0")
            .unwrap()
            .resources = json!({"kv0": {"kinds": ["kv"], "load": {"capacity": 100, "available": 10, "effective_available": 10}}});
        assert_eq!(select_valid_pinned_candidate(&kv_snapshot, Some(&ok_pin), "llm_prefill"), None);
    }

    #[test]
    fn session_affinity_endpoints_for_probes_canonical_and_custom_interface_in_redis() {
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

        let mut conn = redis::Client::open(url.as_str()).unwrap().get_connection().unwrap();
        let _: () = redis::cmd("HSET")
            .arg("omni:lb:sess:role_a::sess-42")
            .arg("dest_ip").arg("10.0.1.1")
            .arg("dest_port").arg("11001")
            .arg("dest_boot_id").arg("boot-a")
            .query(&mut conn)
            .unwrap();
        let _: () = redis::cmd("HSET")
            .arg("omni:lb:sess:role_b:encode:sess-42")
            .arg("dest_ip").arg("10.0.1.2")
            .arg("dest_port").arg("11002")
            .arg("dest_boot_id").arg("boot-b")
            .query(&mut conn)
            .unwrap();

        let registry = ServiceRegistry::new(RegistryConfig::new(
            "entry",
            "127.0.0.1",
            10000,
            1,
            &url,
        ))
        .unwrap();
        let now = timestamp();
        {
            let mut cache = registry.inner.cache.write().unwrap();
            for (role, ip, port, boot, mm_port) in [
                ("role_a", "10.0.1.1", 11001i64, "boot-a", 41001i64),
                ("role_b", "10.0.1.2", 11002i64, "boot-b", 41002i64),
            ] {
                let meta: RoleMeta = serde_json::from_value(json!({
                    "name": role,
                    "ip": ip,
                    "port": port,
                    "instance_id": format!("{role}-0"),
                    "dp_size": 1,
                    "boot_id": boot,
                    "heartbeat_ts": now,
                    "memory_manager": {"ip": ip, "port": mm_port},
                }))
                .unwrap();
                cache
                    .entry(role.to_owned())
                    .or_default()
                    .insert(meta.instance_id.clone(), meta);
            }
        }
        let mut ep_roles: BTreeMap<String, Vec<String>> = BTreeMap::new();
        ep_roles.insert("10.0.1.1:41001".into(), vec!["role_a".into()]);
        ep_roles.insert("10.0.1.2:41002".into(), vec!["role_b".into()]);
        let mut role_ifaces = BTreeMap::new();
        role_ifaces.insert("role_a".into(), "prefill".into());
        role_ifaces.insert("role_b".into(), "encode".into());

        let (resolved, observed_tokens) = omni_native_runtime::task::block_on(registry.session_affinity_endpoints_for(
            &["role_a".into(), "role_b".into()],
            &ep_roles,
            "sess-42",
            Some(&role_ifaces),
            None,
            300,
        ));
        assert_eq!(resolved.get("role_a").map(String::as_str), Some("10.0.1.1:41001"));
        assert_eq!(resolved.get("role_b").map(String::as_str), Some("10.0.1.2:41002"));
        assert!(observed_tokens.is_empty());
        let _ = registry.stop();
    }

    fn spawn_ephemeral_redis() -> (String, std::process::Child) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let child = std::process::Command::new("redis-server")
            .args([
                "--port",
                &port.to_string(),
                "--save",
                "",
                "--appendonly",
                "no",
                "--bind",
                "127.0.0.1",
            ])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("redis-server must be available on PATH");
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
        assert!(ready, "ephemeral redis-server failed to start");
        (url, child)
    }

    #[test]
    fn deferred_commit_session_and_round_robin_do_not_persist_until_commit() {
        struct Guard(std::process::Child);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
        let (url, child) = spawn_ephemeral_redis();
        let _guard = Guard(child);
        let mut conn = redis::Client::open(url.as_str())
            .unwrap()
            .get_connection()
            .unwrap();

        let mut cfg_p0 = RegistryConfig::new("llm_prefill", "10.0.2.1", 12001, 1, &url);
        cfg_p0.boot_id = "boot-p0".into();
        let p0 = ServiceRegistry::new(cfg_p0).unwrap();
        p0.heartbeat().unwrap();

        let mut cfg_p1 = RegistryConfig::new("llm_prefill", "10.0.2.2", 12002, 1, &url);
        cfg_p1.boot_id = "boot-p1".into();
        let p1 = ServiceRegistry::new(cfg_p1).unwrap();
        p1.heartbeat().unwrap();

        // 1. Stateful SessionLoadBalance (TTL=60s): save_decision=false must not write Redis or dispatch_load.
        let mut entry_cfg = RegistryConfig::new("entry", "127.0.0.1", 12000, 1, &url);
        entry_cfg.query_interval = 0.0;
        entry_cfg.scheduling.enabled = true;
        entry_cfg.scheduling.session_ttl_seconds = 60;
        let entry = ServiceRegistry::new(entry_cfg).unwrap();
        let sess_spec = LoadBalanceSpec::Session {
            route_key: "req.session_id".into(),
            keep_sequential_order: true,
            session_ttl_seconds: Some(60),
        };
        let query: RouteRequests = IndexMap::from([(
            "llm_prefill".into(),
            IndexMap::from([("generate".into(), (sess_spec.clone(), 1))]),
        )]);
        let deferred = entry
            .select_route_decision("sess-defer-1", &query, true, None, None, true, false)
            .unwrap();
        assert!(!deferred.is_committed());
        let chosen = &deferred.candidates["llm_prefill"]["generate"][0];
        let sess_key = "omni:lb:sess:llm_prefill::sess-defer-1";
        let exists_before: i64 = redis::cmd("EXISTS")
            .arg(sess_key)
            .query(&mut conn)
            .unwrap();
        assert_eq!(exists_before, 0, "uncommitted session route must not write Redis");
        assert_eq!(
            entry
                .inner
                .dispatch_load
                .lock()
                .unwrap()
                .pending(&chosen.instance_id, &chosen.boot_id, chosen.dp_idx, 0),
            0,
            "uncommitted route must not increment dispatch_load"
        );
        // Dropping without committing must keep Redis clean.
        drop(deferred);
        let exists_after_drop: i64 = redis::cmd("EXISTS")
            .arg(sess_key)
            .query(&mut conn)
            .unwrap();
        assert_eq!(exists_after_drop, 0);

        // Now select again with save_decision=false and explicitly commit().
        let deferred2 = entry
            .select_route_decision("sess-defer-1", &query, true, None, None, true, false)
            .unwrap();
        let chosen2 = deferred2.candidates["llm_prefill"]["generate"][0].clone();
        deferred2.commit().unwrap();
        assert!(deferred2.is_committed());
        let exists_after_commit: i64 = redis::cmd("EXISTS")
            .arg(sess_key)
            .query(&mut conn)
            .unwrap();
        assert_eq!(exists_after_commit, 1, "commit() must persist session record to Redis");
        assert_eq!(
            entry
                .inner
                .dispatch_load
                .lock()
                .unwrap()
                .pending(&chosen2.instance_id, &chosen2.boot_id, chosen2.dp_idx, 0),
            1,
            "commit() must record dispatch_load once"
        );
        // Calling commit() twice must be idempotent.
        deferred2.commit().unwrap();
        assert_eq!(
            entry
                .inner
                .dispatch_load
                .lock()
                .unwrap()
                .pending(&chosen2.instance_id, &chosen2.boot_id, chosen2.dp_idx, 0),
            1,
            "second commit() must be an idempotent no-op"
        );

        // save_decision=true persists immediately.
        let immediate = entry
            .select_route_decision("sess-immediate-1", &query, true, None, None, true, true)
            .unwrap();
        assert!(immediate.is_committed());
        let imm_exists: i64 = redis::cmd("EXISTS")
            .arg("omni:lb:sess:llm_prefill::sess-immediate-1")
            .query(&mut conn)
            .unwrap();
        assert_eq!(imm_exists, 1);

        // 2. RoundRobin (scheduling disabled): save_decision=false does not advance cursor until commit().
        let mut rr_cfg = RegistryConfig::new("entry-rr", "127.0.0.1", 12005, 1, &url);
        rr_cfg.query_interval = 0.0;
        rr_cfg.scheduling.enabled = false;
        let entry_rr = ServiceRegistry::new(rr_cfg).unwrap();
        let rr_query: RouteRequests = IndexMap::from([(
            "llm_prefill".into(),
            IndexMap::from([("generate".into(), (LoadBalanceSpec::RoundRobin, 1))]),
        )]);
        let peek_a = entry_rr
            .select_route_decision("s1", &rr_query, true, None, None, true, false)
            .unwrap();
        let peek_b = entry_rr
            .select_route_decision("s2", &rr_query, true, None, None, true, false)
            .unwrap();
        assert_eq!(
            peek_a.paths["llm_prefill"]["generate"][0],
            peek_b.paths["llm_prefill"]["generate"][0],
            "uncommitted RoundRobin must not advance cursor"
        );
        peek_a.commit().unwrap();
        let peek_after_commit = entry_rr
            .select_route_decision("s3", &rr_query, true, None, None, true, false)
            .unwrap();
        assert_ne!(
            peek_a.paths["llm_prefill"]["generate"][0],
            peek_after_commit.paths["llm_prefill"]["generate"][0],
            "commit() must advance RoundRobin cursor to next replica"
        );
    }

    #[test]
    fn custom_derived_load_balance_strategy_supports_deferred_commit_and_immediate_save() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct Guard(std::process::Child);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
        let (url, child) = spawn_ephemeral_redis();
        let _guard = Guard(child);

        let mut cfg_r = RegistryConfig::new("custom_worker", "10.0.3.1", 13001, 1, &url);
        cfg_r.boot_id = "boot-cw-0".into();
        let worker = ServiceRegistry::new(cfg_r).unwrap();
        worker.heartbeat().unwrap();

        struct CounterCommit {
            counter: Arc<AtomicUsize>,
        }
        impl RouteCommitAction for CounterCommit {
            fn kind(&self) -> &'static str {
                "custom_counter"
            }
            fn commit_async(&self) -> BalanceFuture<'_, ()> {
                let counter = self.counter.clone();
                Box::pin(async move {
                    counter.fetch_add(1, Ordering::AcqRel);
                    Ok(())
                })
            }
        }
        struct DerivedCounterStrategy {
            commits: Arc<AtomicUsize>,
            slots: RwLock<Vec<RouteAddress>>,
        }
        impl LoadBalanceStrategy for DerivedCounterStrategy {
            fn strategy_name(&self) -> &'static str {
                "derived.counter.v1"
            }
            fn update_role_async<'a>(
                &'a self,
                replicas: &'a IndexMap<String, RoleMeta>,
            ) -> BalanceFuture<'a, ()> {
                Box::pin(async move {
                    let addrs = replicas
                        .values()
                        .map(|m| (m.ip.clone(), m.port, 0, m.ipc_path.clone()))
                        .collect();
                    *self.slots.write().unwrap() = addrs;
                    Ok(())
                })
            }
            fn select_async<'a>(
                &'a self,
                request: BalanceSelectionRequest<'a>,
            ) -> BalanceFuture<'a, crate::discovery::balance::BalanceSelectionOutcome> {
                Box::pin(async move {
                    let chosen = self.slots.read().unwrap().first().cloned();
                    let selected = chosen.map(|addr| vec![addr]);
                    if request.save_decision {
                        self.commits.fetch_add(1, Ordering::AcqRel);
                        Ok(crate::discovery::balance::BalanceSelectionOutcome {
                            selected,
                            pending_commit: None,
                        })
                    } else {
                        let action: Arc<dyn RouteCommitAction> = Arc::new(CounterCommit {
                            counter: self.commits.clone(),
                        });
                        Ok(crate::discovery::balance::BalanceSelectionOutcome {
                            selected,
                            pending_commit: Some(action),
                        })
                    }
                })
            }
        }

        let commit_counter = Arc::new(AtomicUsize::new(0));
        let mut entry_cfg = RegistryConfig::new("entry", "127.0.0.1", 13000, 1, &url);
        entry_cfg.query_interval = 0.0;
        let entry = ServiceRegistry::new(entry_cfg).unwrap();
        let shared_counter = commit_counter.clone();
        entry
            .register_load_balance_strategy(
                "derived.counter.v1",
                Arc::new(move |_ctx| {
                    Ok(Arc::new(DerivedCounterStrategy {
                        commits: shared_counter.clone(),
                        slots: RwLock::new(Vec::new()),
                    }) as Arc<dyn LoadBalanceStrategy>)
                }),
            )
            .unwrap();

        let custom_spec = LoadBalanceSpec::Custom {
            name: "derived.counter.v1".into(),
            keyed: false,
            route_key: None,
            input_key_name: None,
            keep_sequential_order: false,
            session_ttl_seconds: None,
            params_json: None,
        };
        let query: RouteRequests = IndexMap::from([(
            "custom_worker".into(),
            IndexMap::from([("run".into(), (custom_spec, 1))]),
        )]);
        let deferred = entry
            .select_route_decision("s1", &query, true, None, None, true, false)
            .unwrap();
        assert_eq!(commit_counter.load(Ordering::Acquire), 0);
        assert!(!deferred.is_committed());
        deferred.commit().unwrap();
        assert_eq!(commit_counter.load(Ordering::Acquire), 1);
        deferred.commit().unwrap();
        assert_eq!(commit_counter.load(Ordering::Acquire), 1);

        let immediate = entry
            .select_route_decision("s2", &query, true, None, None, true, true)
            .unwrap();
        assert!(immediate.is_committed());
        assert_eq!(commit_counter.load(Ordering::Acquire), 2);
    }

    #[test]
    fn pinned_targets_and_eval_committed_honored_in_unscheduled_round_robin_and_custom_strategies() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct Guard(std::process::Child);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
        let (url, child) = spawn_ephemeral_redis();
        let _guard = Guard(child);

        let mut cfg0 = RegistryConfig::new("worker", "10.0.9.1", 19101, 1, &url);
        cfg0.boot_id = "boot-0".into();
        let w0 = ServiceRegistry::new(cfg0).unwrap();
        w0.heartbeat().unwrap();

        let mut cfg1 = RegistryConfig::new("worker", "10.0.9.2", 19102, 1, &url);
        cfg1.boot_id = "boot-1".into();
        let w1 = ServiceRegistry::new(cfg1).unwrap();
        w1.heartbeat().unwrap();

        // 1. Unscheduled RoundRobin honors pinned_targets without advancing cursor again.
        let mut e_rr_cfg = RegistryConfig::new("entry-rr", "127.0.0.1", 19100, 1, &url);
        e_rr_cfg.query_interval = 0.0;
        e_rr_cfg.scheduling.enabled = false;
        let entry_rr = ServiceRegistry::new(e_rr_cfg).unwrap();
        let rr_query: RouteRequests = IndexMap::from([(
            "worker".into(),
            IndexMap::from([("run".into(), (LoadBalanceSpec::RoundRobin, 1))]),
        )]);
        let pin_meta = json!({
            "cache_affinity_hints": {
                "pinned_targets": {
                    "worker": {
                        "instance_id": w1.current_role_meta().unwrap().instance_id,
                        "boot_id": "boot-1",
                        "dp_idx": 0,
                        "eval_noted": true,
                        "eval_committed": true,
                        "strict": true
                    }
                }
            }
        });
        let sel1 = entry_rr
            .select_route_decision("s1", &rr_query, true, Some(&pin_meta), None, true, true)
            .unwrap();
        let sel2 = entry_rr
            .select_route_decision("s1", &rr_query, true, Some(&pin_meta), None, true, true)
            .unwrap();
        assert_eq!(sel1.candidates["worker"]["run"][0].ip, "10.0.9.2");
        assert_eq!(sel2.candidates["worker"]["run"][0].ip, "10.0.9.2");

        // 2. Scheduled Custom strategy honors pinned_targets + eval_committed without double-committing.
        let calls = Arc::new(AtomicUsize::new(0));
        struct CountingStrategy {
            calls: Arc<AtomicUsize>,
            slots: RwLock<Vec<RouteAddress>>,
        }
        impl LoadBalanceStrategy for CountingStrategy {
            fn strategy_name(&self) -> &'static str {
                "custom.pin_test"
            }
            fn update_role_async<'a>(&'a self, replicas: &'a IndexMap<String, RoleMeta>) -> BalanceFuture<'a, ()> {
                Box::pin(async move {
                    *self.slots.write().unwrap() = replicas
                        .values()
                        .map(|m| (m.ip.clone(), m.port, 0, m.ipc_path.clone()))
                        .collect();
                    Ok(())
                })
            }
            fn select_async<'a>(&'a self, _req: BalanceSelectionRequest<'a>) -> BalanceFuture<'a, crate::discovery::balance::BalanceSelectionOutcome> {
                Box::pin(async move {
                    self.calls.fetch_add(1, Ordering::AcqRel);
                    Ok(crate::discovery::balance::BalanceSelectionOutcome {
                        selected: self.slots.read().unwrap().first().cloned().map(|a| vec![a]),
                        pending_commit: None,
                    })
                })
            }
        }
        let mut e_cust_cfg = RegistryConfig::new("entry-cust", "127.0.0.1", 19110, 1, &url);
        e_cust_cfg.query_interval = 0.0;
        e_cust_cfg.scheduling.enabled = true;
        let entry_cust = ServiceRegistry::new(e_cust_cfg).unwrap();
        let calls_ref = calls.clone();
        entry_cust
            .register_load_balance_strategy(
                "custom.pin_test",
                Arc::new(move |_| {
                    Ok(Arc::new(CountingStrategy {
                        calls: calls_ref.clone(),
                        slots: RwLock::new(Vec::new()),
                    }) as Arc<dyn LoadBalanceStrategy>)
                }),
            )
            .unwrap();
        let cust_spec = LoadBalanceSpec::Custom {
            name: "custom.pin_test".into(),
            keyed: false,
            route_key: None,
            input_key_name: None,
            keep_sequential_order: false,
            session_ttl_seconds: None,
            params_json: None,
        };
        let cust_query: RouteRequests = IndexMap::from([(
            "worker".into(),
            IndexMap::from([("run".into(), (cust_spec, 1))]),
        )]);
        let sel_cust = entry_cust
            .select_route_decision("s2", &cust_query, true, Some(&pin_meta), None, true, true)
            .unwrap();
        assert_eq!(sel_cust.candidates["worker"]["run"][0].ip, "10.0.9.2");
        assert_eq!(calls.load(Ordering::Acquire), 0, "eval_committed custom pin must not invoke strategy twice");
    }

    #[test]
    fn sub_macro_rendezvous_scores_are_order_independent_and_minimal_disruption() {
        let mk = |inst: &str, dp: i64| RoleRouteCandidate {
            role: "llm_prefill".into(),
            instance_id: inst.into(),
            boot_id: "b1".into(),
            ip: "10.0.0.1".into(),
            port: 30000,
            dp_idx: dp,
            ipc_path: None,
        };
        let cands = vec![mk("node-a", 0), mk("node-a", 1), mk("node-b", 0), mk("node-b", 1)];
        let mut reversed = cands.clone();
        reversed.reverse();
        let seed = deterministic_route_seed_from_str("sys", "prompt-alpha");
        let s1 = compute_sub_macro_rendezvous_scores("llm_prefill", seed, &cands);
        let s2 = compute_sub_macro_rendezvous_scores("llm_prefill", seed, &reversed);
        for (idx, score) in s1.iter().enumerate() {
            let rev_idx = cands.len() - 1 - idx;
            assert!((score - s2[rev_idx]).abs() < 1e-12, "HRW score must be independent of candidate order");
        }
        let winner_idx = s1
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let runner_up_idx = s1
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != winner_idx)
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let runner_up_id = (
            cands[runner_up_idx].instance_id.clone(),
            cands[runner_up_idx].dp_idx,
        );
        // Removing the winner must promote the exact runner-up (minimal disruption).
        let reduced: Vec<_> = cands
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != winner_idx)
            .map(|(_, c)| c.clone())
            .collect();
        let s_reduced = compute_sub_macro_rendezvous_scores("llm_prefill", seed, &reduced);
        let new_winner = s_reduced
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(
            (reduced[new_winner].instance_id.clone(), reduced[new_winner].dp_idx),
            runner_up_id
        );
    }

    #[test]
    fn session_affinity_skips_stateless_roles_and_returns_observed_prompt_tokens() {
        let (redis_url, _redis) = spawn_ephemeral_redis();
        let registry = ServiceRegistry::new(RegistryConfig::new(
            "entry",
            "127.0.0.1",
            10000,
            1,
            &redis_url,
        ))
        .unwrap();
        let now = timestamp();
        {
            let mut cache = registry.inner.cache.write().unwrap();
            for (role, ip, port, mm_port) in [
                ("stateful_p", "10.0.2.1", 31001i64, 41001i64),
                ("stateless_p", "10.0.2.2", 31002i64, 41002i64),
            ] {
                let meta: RoleMeta = serde_json::from_value(json!({
                    "name": role,
                    "ip": ip,
                    "port": port,
                    "instance_id": format!("{role}-inst"),
                    "dp_size": 1,
                    "boot_id": "boot-1",
                    "heartbeat_ts": now,
                    "memory_manager": {"ip": ip, "port": mm_port},
                }))
                .unwrap();
                cache
                    .entry(role.to_owned())
                    .or_default()
                    .insert(meta.instance_id.clone(), meta);
            }
        }
        let client = redis::Client::open(redis_url.as_str()).unwrap();
        let mut conn = client.get_connection().unwrap();
        let _: () = redis::cmd("HSET")
            .arg("omni:lb:sess:stateful_p:prefill:sess-obs-1")
            .arg("dest_ip").arg("10.0.2.1")
            .arg("dest_port").arg("31001")
            .arg("dest_boot_id").arg("boot-1")
            .arg("last_prompt_tokens").arg("2048")
            .query(&mut conn)
            .unwrap();
        let _: () = redis::cmd("HSET")
            .arg("omni:lb:sess:stateless_p:prefill:sess-obs-1")
            .arg("dest_ip").arg("10.0.2.2")
            .arg("dest_port").arg("31002")
            .arg("dest_boot_id").arg("boot-1")
            .arg("last_prompt_tokens").arg("1024")
            .query(&mut conn)
            .unwrap();
        let ep_roles = BTreeMap::from([
            ("10.0.2.1:41001".into(), vec!["stateful_p".into()]),
            ("10.0.2.2:41002".into(), vec!["stateless_p".into()]),
        ]);
        let role_ifaces = BTreeMap::from([
            ("stateful_p".into(), "prefill".into()),
            ("stateless_p".into(), "prefill".into()),
        ]);
        let role_lbs = BTreeMap::from([
            ("stateful_p".into(), LoadBalanceSpec::Session { route_key: "session_id".into(), keep_sequential_order: false, session_ttl_seconds: Some(300) }),
            ("stateless_p".into(), LoadBalanceSpec::Session { route_key: "session_id".into(), keep_sequential_order: false, session_ttl_seconds: Some(0) }),
        ]);
        let (resolved, observed) = omni_native_runtime::task::block_on(registry.session_affinity_endpoints_for(
            &["stateful_p".into(), "stateless_p".into()],
            &ep_roles,
            "sess-obs-1",
            Some(&role_ifaces),
            Some(&role_lbs),
            300,
        ));
        assert_eq!(resolved.get("stateful_p").map(String::as_str), Some("10.0.2.1:41001"));
        assert_eq!(observed.get("stateful_p").copied(), Some(2048));
        assert!(!resolved.contains_key("stateless_p"), "stateless session_ttl_seconds=0 role must skip Redis HMGET");
        assert!(!observed.contains_key("stateless_p"));
        let _ = registry.stop();
    }

    #[test]
    fn liveness_watchdog_downgrades_healthy_recovers_on_touch_and_preserves_draining() {
        let cfg = RegistryConfig::new(
            "watchdog_role",
            "127.0.0.1",
            51001,
            1,
            "redis://127.0.0.1:1/0",
        );
        let registry = ServiceRegistry::new(cfg).unwrap();
        assert!(!registry.is_liveness_watchdog_expired());
        assert_eq!(registry.inner.effective_status("healthy"), "healthy");

        // CAS status transitions never overwrite draining/offline.
        assert!(registry.compare_and_set_status("healthy", "unhealthy").unwrap());
        assert!(!registry.compare_and_set_status("healthy", "draining").unwrap());
        assert!(registry.compare_and_set_status("unhealthy", "healthy").unwrap());

        registry.enable_liveness_watchdog(0.04).unwrap();
        assert_eq!(registry.inner.effective_status("healthy"), "healthy");

        std::thread::sleep(Duration::from_millis(70));
        assert!(registry.is_liveness_watchdog_expired());
        assert_eq!(registry.inner.effective_status("healthy"), "unhealthy");
        assert_eq!(
            registry.inner.effective_status("draining"),
            "draining",
            "watchdog must never clobber draining status"
        );
        assert_eq!(
            registry.inner.effective_status("offline"),
            "offline",
            "watchdog must never clobber offline status"
        );

        // Touching liveness immediately restores healthy effective status.
        registry.touch_liveness();
        assert!(!registry.is_liveness_watchdog_expired());
        assert_eq!(registry.inner.effective_status("healthy"), "healthy");

        registry.disable_liveness_watchdog();
        std::thread::sleep(Duration::from_millis(70));
        assert!(!registry.is_liveness_watchdog_expired());
    }
}
