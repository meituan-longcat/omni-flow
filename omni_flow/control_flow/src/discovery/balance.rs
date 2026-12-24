//! Local cursors and Redis-backed affinity with no global routing lock.
use super::redis_pool::RedisPool;
use omni_native_runtime::{io::StateMutex, task::block_on};
use super::utils::{RoleMeta, RoleRouteCandidate};
use super::{DiscoveryError, Result};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

fn default_session_route() -> String { "req.session_id".into() }

pub type RouteAddress = (String, i64, i64, Option<String>);
pub type BalanceFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T>> + Send + 'a>>;

/// Extensible deferred-commit contract implemented by every LoadBalance strategy
/// (built-in or derived) and auxiliary routing state recorder (e.g. dispatch load,
/// prefix affinity).
///
/// When a routing call runs with `save_decision = false`, strategies return one or
/// more `Arc<dyn RouteCommitAction>` objects without mutating persistent state.
/// Calling `commit_async()` persists the decision; dropping it leaves zero side effects.
pub trait RouteCommitAction: Send + Sync {
    fn kind(&self) -> &'static str;
    fn is_dispatch_load(&self) -> bool {
        false
    }
    fn commit_async(&self) -> BalanceFuture<'_, ()>;
    fn commit_filtered_async(&self, include_dispatch_load: bool) -> BalanceFuture<'_, ()> {
        Box::pin(async move {
            if !include_dispatch_load && self.is_dispatch_load() {
                return Ok(());
            }
            self.commit_async().await
        })
    }
}

/// Composable, idempotent commit handle returned when downstream routing runs with
/// `save_decision = false`.
///
/// Any built-in or custom `LoadBalanceStrategy` contributes its own `RouteCommitAction`
/// into this handle; callers finalize persistence by calling `commit_async()` / `commit()`,
/// or drop the handle to abandon a speculative route cleanly.
#[derive(Clone, Default)]
pub struct RouteDecisionCommit {
    actions: Arc<StateMutex<Option<Vec<Arc<dyn RouteCommitAction>>>>>,
    committed: Arc<AtomicBool>,
}

impl std::fmt::Debug for RouteDecisionCommit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RouteDecisionCommit")
            .field("committed", &self.is_committed())
            .finish()
    }
}

impl RouteDecisionCommit {
    pub fn new(actions: Vec<Arc<dyn RouteCommitAction>>) -> Self {
        let empty = actions.is_empty();
        Self {
            actions: Arc::new(StateMutex::new((!empty).then_some(actions))),
            committed: Arc::new(AtomicBool::new(empty)),
        }
    }

    pub fn combine(handles: impl IntoIterator<Item = RouteDecisionCommit>) -> Self {
        let items: Vec<RouteDecisionCommit> = handles
            .into_iter()
            .filter(|handle| !handle.is_committed())
            .collect();
        if items.is_empty() {
            return Self::default();
        }
        let action: Arc<dyn RouteCommitAction> = Arc::new(CompositeCommitAction { handles: items });
        Self::new(vec![action])
    }

    pub fn is_committed(&self) -> bool {
        self.committed.load(Ordering::Acquire)
    }

    async fn commit_internal_async(&self, include_dispatch_load: bool) -> Result<()> {
        if self.is_committed() {
            return Ok(());
        }
        let mut guard = self.actions.lock_async().await;
        if self.is_committed() {
            return Ok(());
        }
        let Some(actions) = guard.as_ref() else {
            self.committed.store(true, Ordering::Release);
            return Ok(());
        };
        for action in actions {
            action.commit_filtered_async(include_dispatch_load).await?;
        }
        *guard = None;
        self.committed.store(true, Ordering::Release);
        Ok(())
    }

    pub async fn commit_async(&self) -> Result<()> {
        self.commit_internal_async(true).await
    }

    pub fn commit(&self) -> Result<()> {
        block_on(self.commit_async())
    }

    pub async fn commit_strategy_only_async(&self) -> Result<()> {
        self.commit_internal_async(false).await
    }

    pub fn commit_strategy_only(&self) -> Result<()> {
        block_on(self.commit_strategy_only_async())
    }
}

struct CompositeCommitAction {
    handles: Vec<RouteDecisionCommit>,
}

impl RouteCommitAction for CompositeCommitAction {
    fn kind(&self) -> &'static str {
        "composite"
    }

    fn commit_async(&self) -> BalanceFuture<'_, ()> {
        self.commit_filtered_async(true)
    }

    fn commit_filtered_async(&self, include_dispatch_load: bool) -> BalanceFuture<'_, ()> {
        Box::pin(async move {
            for handle in &self.handles {
                handle.commit_internal_async(include_dispatch_load).await?;
            }
            Ok(())
        })
    }
}

/// Uniform selection request passed to any built-in or derived `LoadBalanceStrategy`.
pub struct BalanceSelectionRequest<'a> {
    pub session_key: &'a str,
    pub count: i64,
    pub preferred: Option<&'a RoleRouteCandidate>,
    pub candidates: &'a [RoleRouteCandidate],
    pub force_override: bool,
    pub save_decision: bool,
    pub gc_id: Option<&'a str>,
    /// Optional prompt token length of the current request (`0` = unknown/unset).
    /// Recorded on stateful `omni:lb:sess:*` bindings as `last_prompt_tokens`
    /// so sub-macro cache-aware routing bounds session hit credit accurately.
    pub prompt_tokens: usize,
}

/// Result of `LoadBalanceStrategy::select_async`: selected destination addresses plus
/// an optional deferred `RouteCommitAction` when `save_decision == false`.
pub struct BalanceSelectionOutcome {
    pub selected: Option<Vec<RouteAddress>>,
    pub pending_commit: Option<Arc<dyn RouteCommitAction>>,
}

/// Generic extensible trait for every LoadBalance strategy (`RoundRobin`, `Broadcast`,
/// `Keyed`/`Session`, and future custom/derived strategies).
///
/// Implementing this trait allows any derived load-balance strategy to support both
/// immediate persistence (`save_decision = true`) and deferred commit (`save_decision = false`)
/// uniformly across `ServiceRegistry`, `entry.cache_route`, and Python bindings.
pub trait LoadBalanceStrategy: Send + Sync {
    fn strategy_name(&self) -> &'static str;
    fn is_keyed(&self) -> bool {
        false
    }
    fn update_role_async<'a>(&'a self, replicas: &'a IndexMap<String, RoleMeta>) -> BalanceFuture<'a, ()>;
    /// Check an existing sticky binding (e.g. Redis session affinity).
    /// When `save_decision == false`, must be strictly read-only (no TTL/write mutation).
    fn existing_async<'a>(
        &'a self,
        session_key: &'a str,
        candidates: &'a [RoleRouteCandidate],
        save_decision: bool,
    ) -> BalanceFuture<'a, Option<RouteAddress>> {
        let _ = (session_key, candidates, save_decision);
        Box::pin(async { Ok(None) })
    }
    /// Check an existing sticky binding together with the graph-call (`gc_id`)
    /// that last bound it, so converging fan-in edges of the same `gc_id` never
    /// migrate mid-request to a different DP replica.
    fn existing_with_gc_async<'a>(
        &'a self,
        session_key: &'a str,
        candidates: &'a [RoleRouteCandidate],
        save_decision: bool,
    ) -> BalanceFuture<'a, Option<(RouteAddress, Option<String>)>> {
        Box::pin(async move {
            Ok(self
                .existing_async(session_key, candidates, save_decision)
                .await?
                .map(|addr| (addr, None)))
        })
    }
    /// Refresh an existing sticky binding's `dest_gc_id` so subsequent
    /// converging edges of the same `gc_id` stay pinned to this DP replica.
    fn pin_existing_gc_async<'a>(
        &'a self,
        session_key: &'a str,
        candidates: &'a [RoleRouteCandidate],
        gc_id: Option<&'a str>,
    ) -> BalanceFuture<'a, ()> {
        let _ = (session_key, candidates, gc_id);
        Box::pin(async { Ok(()) })
    }
    fn pin_existing_gc_with_tokens_async<'a>(
        &'a self,
        session_key: &'a str,
        candidates: &'a [RoleRouteCandidate],
        gc_id: Option<&'a str>,
        _prompt_tokens: usize,
    ) -> BalanceFuture<'a, ()> {
        self.pin_existing_gc_async(session_key, candidates, gc_id)
    }
    /// Select routes under this strategy.
    /// - `request.save_decision == true`: persist state immediately, return `pending_commit: None`.
    /// - `request.save_decision == false`: perform zero persistent writes and return
    ///   `pending_commit: Some(...)` so callers can persist via `commit_async()`.
    fn select_async<'a>(&'a self, request: BalanceSelectionRequest<'a>) -> BalanceFuture<'a, BalanceSelectionOutcome>;
    /// Optional deferred commit action to refresh/re-assert an existing sticky hit
    /// returned by `existing_async(..., save_decision=false)`.
    fn commit_existing_action(
        &self,
        _session_key: &str,
        _target: &RoleRouteCandidate,
        _candidates: &[RoleRouteCandidate],
        _force_override: bool,
        _gc_id: Option<&str>,
    ) -> Option<Arc<dyn RouteCommitAction>> {
        None
    }
    fn commit_existing_action_with_tokens(
        &self,
        session_key: &str,
        target: &RoleRouteCandidate,
        candidates: &[RoleRouteCandidate],
        force_override: bool,
        gc_id: Option<&str>,
        _prompt_tokens: usize,
    ) -> Option<Arc<dyn RouteCommitAction>> {
        self.commit_existing_action(session_key, target, candidates, force_override, gc_id)
    }
}

/// Context provided to custom `LoadBalanceStrategyFactory` builders.
pub struct StrategyBuildContext<'a> {
    pub spec: &'a LoadBalanceSpec,
    pub role: &'a str,
    pub interface: &'a str,
    pub(in crate::discovery) pool: Arc<RedisPool>,
    pub(in crate::discovery) key_space: super::version::KeySpace,
    pub default_session_ttl_seconds: u64,
}

impl StrategyBuildContext<'_> {
    pub fn resolved_session_ttl_seconds(&self) -> u64 {
        self.spec
            .session_ttl_seconds()
            .unwrap_or(self.default_session_ttl_seconds)
    }
}

pub type LoadBalanceStrategyFactory =
    Arc<dyn Fn(&StrategyBuildContext<'_>) -> Result<Arc<dyn LoadBalanceStrategy>> + Send + Sync>;

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum LoadBalanceSpec {
    RoundRobin,
    Broadcast,
    Keyed {
        #[serde(default = "default_session_route")]
        route_key: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        input_key_name: Option<String>,
        keep_sequential_order: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_ttl_seconds: Option<u64>,
    },
    Session {
        route_key: String,
        keep_sequential_order: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_ttl_seconds: Option<u64>,
    },
    /// Extensible custom strategy resolved through registered `LoadBalanceStrategyFactory`.
    Custom {
        name: String,
        #[serde(default)]
        keyed: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        route_key: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        input_key_name: Option<String>,
        #[serde(default)]
        keep_sequential_order: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_ttl_seconds: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        params_json: Option<String>,
    },
}
impl LoadBalanceSpec {
    pub fn session() -> Self {
        Self::Session {
            route_key: "req.session_id".into(),
            keep_sequential_order: true,
            session_ttl_seconds: None,
        }
    }
    pub fn keyed(route_key: impl Into<String>, keep_sequential_order: bool) -> Self {
        Self::Keyed {
            route_key: route_key.into(),
            input_key_name: None,
            keep_sequential_order,
            session_ttl_seconds: None,
        }
    }
    pub fn session_ttl_seconds(&self) -> Option<u64> {
        match self {
            Self::Keyed { session_ttl_seconds, .. }
            | Self::Session { session_ttl_seconds, .. }
            | Self::Custom { session_ttl_seconds, .. } => *session_ttl_seconds,
            _ => None,
        }
    }
    pub fn custom_name(&self) -> Option<&str> {
        match self {
            Self::Custom { name, .. } => Some(name.as_str()),
            _ => None,
        }
    }
    pub fn is_session(&self) -> bool {
        matches!(self, Self::Session { .. })
    }
    pub fn from_strategy_info(info: Option<&crate::graph::model::StrategyInfo>) -> Result<Self> {
        let normalized = crate::graph::queries::load_balance(info);
        let mut raw = serde_json::to_value(&normalized.details)
            .map_err(|error| DiscoveryError::Invalid(error.to_string()))?;
        let object = raw
            .as_object_mut()
            .ok_or_else(|| DiscoveryError::Invalid("load_balance details must be an object".into()))?;
        let kind = normalized
            .name
            .strip_suffix("LoadBalance")
            .unwrap_or(&normalized.name);
        if matches!(kind, "RoundRobin" | "Broadcast" | "Keyed" | "Session" | "Custom") {
            object.insert("type".into(), serde_json::json!(kind));
        } else {
            object.insert("type".into(), serde_json::json!("Custom"));
            object.entry("name").or_insert_with(|| serde_json::json!(kind));
        }
        if normalized.name == "KeyedLoadBalance" || normalized.name == "SessionLoadBalance" {
            object
                .entry("route_key")
                .or_insert_with(|| serde_json::json!("req.session_id"));
            object
                .entry("keep_sequential_order")
                .or_insert_with(|| serde_json::json!(normalized.name == "SessionLoadBalance"));
        }
        serde_json::from_value(raw).map_err(|error| DiscoveryError::Invalid(error.to_string()))
    }
    pub fn is_keyed(&self) -> bool {
        matches!(
            self,
            Self::Keyed { .. } | Self::Session { .. } | Self::Custom { keyed: true, .. }
        )
    }
    pub fn input_key_name(&self) -> Option<&str> {
        match self {
            Self::Keyed { input_key_name, .. } | Self::Custom { input_key_name, .. } => {
                input_key_name.as_deref()
            }
            _ => None,
        }
    }
    pub fn route_key(&self) -> Option<&str> {
        match self {
            Self::Keyed { route_key, .. } | Self::Session { route_key, .. } => Some(route_key),
            Self::Custom { route_key, .. } => route_key.as_deref(),
            _ => None,
        }
    }
}
#[derive(Default)]
struct RoundRobinState {
    replicas: Vec<(String, i64, i64, Option<String>)>,
    cursor: Option<(usize, i64)>,
}
#[derive(Clone, Default)]
pub struct RoundRobinLoadBalanceStrategy {
    state: Arc<Mutex<RoundRobinState>>,
}
impl RoundRobinLoadBalanceStrategy {
    pub fn snapshot(&self) -> Result<serde_json::Value> {
        let state = self.state.lock().map_err(|_| DiscoveryError::Poisoned)?;
        let map = state
            .replicas
            .iter()
            .enumerate()
            .map(|(index, (ip, port, dp, ipc))| ((ip, port), (dp, index, ipc)))
            .collect::<Vec<_>>();
        let last = state
            .cursor
            .map(|(index, dp)| (index, state.replicas[index].clone(), dp));
        Ok(
            serde_json::json!({"ip_port_list":state.replicas,"ip_port_map":map,"last_access_info":last}),
        )
    }
    pub fn new(replicas: &IndexMap<String, RoleMeta>) -> Result<Self> {
        let strategy = Self::default();
        strategy.update_role(replicas)?;
        Ok(strategy)
    }
    pub fn update_role(&self, replicas: &IndexMap<String, RoleMeta>) -> Result<()> {
        let mut next: Vec<_> = replicas
            .values()
            .filter(|role| role.dp_size > 0)
            .map(|role| {
                (
                    role.ip.clone(),
                    role.port,
                    role.dp_size,
                    role.ipc_path.clone(),
                )
            })
            .collect();
        next.sort_by(|a, b| (&a.0, a.1, a.2).cmp(&(&b.0, b.1, b.2)));
        let mut state = self.state.lock().map_err(|_| DiscoveryError::Poisoned)?;
        let cursor = state.cursor.and_then(|(index, dp)| {
            state
                .replicas
                .get(index)
                .map(|replica| (replica.0.clone(), replica.1, dp))
        });
        state.cursor = match cursor {
            Some((ip, port, dp)) => next
                .iter()
                .enumerate()
                .rev()
                .find(|(_, replica)| replica.0 == ip && replica.1 == port)
                .map(|(index, replica)| (index, dp.min(replica.2)))
                .or_else(|| if next.is_empty() { None } else { Some((0, 0)) }),
            None => {
                if next.is_empty() {
                    None
                } else {
                    Some((0, 0))
                }
            }
        };
        state.replicas = next;
        Ok(())
    }
    pub fn balance(&self, count: i64) -> Result<Option<Vec<RouteAddress>>> {
        self.balance_eligible(count, None)
    }
    pub fn balance_eligible(&self, count: i64, eligible: Option<&[RouteAddress]>) -> Result<Option<Vec<RouteAddress>>> {
        let mut state = self.state.lock().map_err(|_| DiscoveryError::Poisoned)?;
        if state.cursor.is_none() {
            return Ok(None);
        }
        if eligible.is_some_and(|slots| !slots.iter().any(|slot| state.replicas.iter()
            .any(|r| r.0 == slot.0 && r.1 == slot.1 && slot.2 >= 0 && slot.2 < r.2))) {
            return Ok(None);
        }
        let mut output = Vec::new();
        while output.len() < count.max(0) as usize {
            let (mut index, mut dp) = state.cursor.unwrap();
            if dp >= state.replicas[index].2 {
                index = (index + 1) % state.replicas.len();
                dp = 0;
            }
            let (ip, port, _, ipc) = &state.replicas[index];
            if eligible.is_none_or(|slots| slots.iter().any(|s| s.0 == *ip && s.1 == *port && s.2 == dp)) {
                output.push((ip.clone(), *port, dp, ipc.clone()));
            }
            state.cursor = Some((index, dp + 1));
        }
        Ok(Some(output))
    }
    pub fn peek(&self, count: i64) -> Result<Option<Vec<RouteAddress>>> {
        let state = self.state.lock().map_err(|_| DiscoveryError::Poisoned)?;
        let Some(mut cursor) = state.cursor else {
            return Ok(None);
        };
        if state.replicas.is_empty() {
            return Ok(None);
        }
        let mut output = Vec::new();
        while output.len() < count.max(0) as usize {
            let (mut index, mut dp) = cursor;
            if dp >= state.replicas[index].2 {
                index = (index + 1) % state.replicas.len();
                dp = 0;
            }
            let (ip, port, _, ipc) = &state.replicas[index];
            output.push((ip.clone(), *port, dp, ipc.clone()));
            cursor = (index, dp + 1);
        }
        Ok(Some(output))
    }
    pub fn advance_by(&self, steps: usize) -> Result<()> {
        if steps == 0 {
            return Ok(());
        }
        let mut state = self.state.lock().map_err(|_| DiscoveryError::Poisoned)?;
        let Some(mut cursor) = state.cursor else {
            return Ok(());
        };
        if state.replicas.is_empty() {
            return Ok(());
        }
        for _ in 0..steps {
            let (mut index, mut dp) = cursor;
            if dp >= state.replicas[index].2 {
                index = (index + 1) % state.replicas.len();
                dp = 0;
            }
            cursor = (index, dp + 1);
        }
        state.cursor = Some(cursor);
        Ok(())
    }
}

struct RoundRobinCommitAction {
    strategy: RoundRobinLoadBalanceStrategy,
    steps: usize,
}

impl RouteCommitAction for RoundRobinCommitAction {
    fn kind(&self) -> &'static str {
        "round_robin_cursor"
    }

    fn commit_async(&self) -> BalanceFuture<'_, ()> {
        Box::pin(async move { self.strategy.advance_by(self.steps) })
    }
}

impl LoadBalanceStrategy for RoundRobinLoadBalanceStrategy {
    fn strategy_name(&self) -> &'static str {
        "round_robin"
    }

    fn update_role_async<'a>(&'a self, replicas: &'a IndexMap<String, RoleMeta>) -> BalanceFuture<'a, ()> {
        Box::pin(async move { self.update_role(replicas) })
    }

    fn select_async<'a>(&'a self, request: BalanceSelectionRequest<'a>) -> BalanceFuture<'a, BalanceSelectionOutcome> {
        Box::pin(async move {
            if request.save_decision {
                let selected = self.balance(request.count)?;
                Ok(BalanceSelectionOutcome {
                    selected,
                    pending_commit: None,
                })
            } else {
                let selected = self.peek(request.count)?;
                let steps = selected.as_ref().map_or(0, Vec::len);
                let pending_commit: Option<Arc<dyn RouteCommitAction>> = (steps > 0).then(|| {
                    Arc::new(RoundRobinCommitAction {
                        strategy: self.clone(),
                        steps,
                    }) as Arc<dyn RouteCommitAction>
                });
                Ok(BalanceSelectionOutcome {
                    selected,
                    pending_commit,
                })
            }
        })
    }
}

#[derive(Clone, Default)]
pub struct BroadcastLoadBalanceStrategy {
    replicas: Arc<RwLock<Vec<RouteAddress>>>,
}
impl BroadcastLoadBalanceStrategy {
    pub fn update_role(&self, replicas: &IndexMap<String, RoleMeta>) -> Result<()> {
        let mut next: Vec<_> = replicas
            .values()
            .filter(|role| role.dp_size > 0)
            .map(|role| (role.ip.clone(), role.port, -1, role.ipc_path.clone()))
            .collect();
        next.sort_by(|a, b| (&a.0, a.1).cmp(&(&b.0, b.1)));
        *self
            .replicas
            .write()
            .map_err(|_| DiscoveryError::Poisoned)? = next;
        Ok(())
    }
    pub fn balance(&self) -> Result<Vec<RouteAddress>> {
        Ok(self
            .replicas
            .read()
            .map_err(|_| DiscoveryError::Poisoned)?
            .clone())
    }
}

impl LoadBalanceStrategy for BroadcastLoadBalanceStrategy {
    fn strategy_name(&self) -> &'static str {
        "broadcast"
    }

    fn update_role_async<'a>(&'a self, replicas: &'a IndexMap<String, RoleMeta>) -> BalanceFuture<'a, ()> {
        Box::pin(async move { self.update_role(replicas) })
    }

    fn select_async<'a>(&'a self, _request: BalanceSelectionRequest<'a>) -> BalanceFuture<'a, BalanceSelectionOutcome> {
        Box::pin(async move {
            Ok(BalanceSelectionOutcome {
                selected: Some(self.balance()?),
                pending_commit: None,
            })
        })
    }
}

const ASSIGN_AFFINITY: &str = r#"
local slots = cjson.decode(ARGV[2])
local preferred = tonumber(ARGV[4]) or 0
local force_override = (ARGV[5] == '1')
local gc_id = ARGV[6] or ''
local prompt_tokens = tonumber(ARGV[7]) or 0
local old = redis.call('HMGET', KEYS[1], 'dest_ip', 'dest_port', 'dest_dp_idx', 'dest_boot_id', 'dest_gc_id')
if old[1] then
    for i, slot in ipairs(slots) do
        if old[1] == slot[1] and old[2] == tostring(slot[2]) and old[3] == tostring(slot[3]) and (old[4] or '') == slot[5] then
            local same_gc = (gc_id ~= '' and (old[5] or '') == gc_id)
            if same_gc or not force_override or preferred <= 0 or preferred == i then
                if gc_id ~= '' and (old[5] or '') ~= gc_id then
                    redis.call('HSET', KEYS[1], 'dest_gc_id', gc_id)
                end
                if prompt_tokens > 0 then
                    redis.call('HSET', KEYS[1], 'last_prompt_tokens', tostring(prompt_tokens))
                end
                redis.call('EXPIRE', KEYS[1], ARGV[1])
                return i
            end
            break
        end
    end
    local old_count = ARGV[3] .. old[1] .. ':' .. old[2] .. ':' .. old[3]
    redis.call('DEL', KEYS[1])
    if tonumber(redis.call('GET', old_count) or '0') > 0 then redis.call('DECR', old_count) end
end
if #slots == 0 then return 0 end
local best
if preferred > 0 and preferred <= #slots then
    best = preferred
else
    local minimum = tonumber(redis.call('GET', KEYS[2]) or '0')
    local label = slots[1][1] .. ':' .. tostring(slots[1][2]) .. ':' .. tostring(slots[1][3])
    best = 1
    for i = 2, #slots do
        local count = tonumber(redis.call('GET', KEYS[i+1]) or '0')
        local next_label = slots[i][1] .. ':' .. tostring(slots[i][2]) .. ':' .. tostring(slots[i][3])
        if count < minimum or (count == minimum and next_label < label) then best, minimum, label = i, count, next_label end
    end
end
local slot = slots[best]
if prompt_tokens > 0 then
    redis.call('HSET', KEYS[1], 'dest_ip', slot[1], 'dest_port', tostring(slot[2]), 'dest_dp_idx', tostring(slot[3]), 'dest_boot_id', slot[5], 'dest_gc_id', gc_id, 'last_prompt_tokens', tostring(prompt_tokens))
else
    redis.call('HSET', KEYS[1], 'dest_ip', slot[1], 'dest_port', tostring(slot[2]), 'dest_dp_idx', tostring(slot[3]), 'dest_boot_id', slot[5], 'dest_gc_id', gc_id)
end
redis.call('EXPIRE', KEYS[1], ARGV[1])
redis.call('INCR', KEYS[best+1])
return best
"#;
const RELEASE_AFFINITY: &str = r#"
local old = redis.call('HMGET', KEYS[1], 'dest_ip', 'dest_port', 'dest_dp_idx')
if not old[1] then return 0 end
redis.call('DEL', KEYS[1])
local count = ARGV[1] .. old[1] .. ':' .. old[2] .. ':' .. old[3]
if tonumber(redis.call('GET', count) or '0') > 0 then redis.call('DECR', count) end
return 1
"#;

#[derive(Clone)]
pub struct KeyedLoadBalanceStrategy {
    role: String,
    interface: String,
    pool: Arc<RedisPool>,
    key_space: super::version::KeySpace,
    session_ttl: u64,
    slots: Arc<RwLock<Arc<Vec<RouteAddress>>>>,
    boots: Arc<RwLock<BTreeMap<(String,i64),String>>>,
    update: Arc<StateMutex<()>>,
}
impl KeyedLoadBalanceStrategy {
    #[cfg(test)]
    pub(super) fn new(
        role: String,
        interface: String,
        pool: Arc<RedisPool>,
        session_ttl: f64,
    ) -> Self {
        Self::new_in(role, interface, pool, super::version::KeySpace::default(), session_ttl)
    }
    pub(super) fn new_in(
        role: String,
        interface: String,
        pool: Arc<RedisPool>,
        key_space: super::version::KeySpace,
        session_ttl: f64,
    ) -> Self {
        Self {
            role,
            interface,
            pool,
            key_space,
            session_ttl: (session_ttl as u64).max(1),
            slots: Arc::new(RwLock::new(Arc::new(Vec::new()))),
            boots: Arc::new(RwLock::new(BTreeMap::new())),
            update: Arc::new(StateMutex::new(())),
        }
    }
    fn encoded_slots(&self,slots:&[RouteAddress])->Result<String> {
        let boots=self.boots.read().map_err(|_|DiscoveryError::Poisoned)?;
        serde_json::to_string(&slots.iter().map(|s|(&s.0,s.1,s.2,&s.3,boots.get(&(s.0.clone(),s.1)).map(String::as_str).unwrap_or(""))).collect::<Vec<_>>())
            .map_err(|e|DiscoveryError::Invalid(e.to_string()))
    }
    fn prefix(&self) -> String {
        self.key_space.session_lb_count_prefix(&self.role, &self.interface)
    }
    fn session_key(&self, session: &str) -> String {
        self.key_space.session_lb_key(&self.role, &self.interface, session)
    }
    fn count_key(&self, slot: &RouteAddress) -> String {
        format!("{}{}:{}:{}", self.prefix(), slot.0, slot.1, slot.2)
    }
    pub fn update_role(&self, replicas: &IndexMap<String, RoleMeta>) -> Result<()> {block_on(self.update_role_async(replicas))}
    pub async fn update_role_async(&self, replicas: &IndexMap<String, RoleMeta>) -> Result<()> {
        let _update = self.update.lock_async().await;
        let mut ordered: Vec<_> = replicas.values().filter(|role| role.dp_size > 0).collect();
        ordered.sort_by(|a, b| (&a.ip, a.port, a.dp_size).cmp(&(&b.ip, b.port, b.dp_size)));
        let mut addresses = IndexMap::new();
        for role in ordered {
            addresses.insert(
                (role.ip.clone(), role.port),
                (role.dp_size, role.ipc_path.clone()),
            );
        }
        let slots: Vec<_> = addresses
            .into_iter()
            .flat_map(|((ip, port), (dp, ipc))| {
                (0..dp).map(move |index| (ip.clone(), port, index, ipc.clone()))
            })
            .collect();
        let boots:BTreeMap<_,_>=replicas.values().map(|m|((m.ip.clone(),m.port),m.boot_id.clone())).collect();
        *self.boots.write().map_err(|_|DiscoveryError::Poisoned)?=boots.clone();
        let valid: BTreeSet<_> = slots
            .iter()
            .map(|slot| (slot.0.clone(), slot.1, slot.2))
            .collect();
        *self.slots.write().map_err(|_| DiscoveryError::Poisoned)? = Arc::new(slots.clone());
        let keys = self.pool.scan_async(&self.key_space.session_lb_pattern(&self.role, &self.interface),200).await?;
        let mut tally = BTreeMap::<(String, i64, i64), u64>::new();
        let mut stale_keys = Vec::new();
        for chunk in keys.chunks(200) {
            let mut pipeline = redis::pipe();
            for key in chunk {
                pipeline
                    .cmd("HMGET")
                    .arg(key)
                    .arg(&["dest_ip", "dest_port", "dest_dp_idx", "dest_boot_id"]);
            }
            let rows: Vec<Vec<Option<String>>> = self.pool.query_pipeline(pipeline).await?;
            for (key, values) in chunk.iter().zip(rows) {
                let Some(ip) = values.first().and_then(Clone::clone) else {
                    continue;
                };
                let port: i64 = values
                    .get(1)
                    .and_then(Option::as_deref)
                    .unwrap_or("")
                    .parse()
                    .map_err(|_| DiscoveryError::Invalid("invalid affinity port".into()))?;
                let dp: i64 = values
                    .get(2)
                    .and_then(Option::as_deref)
                    .unwrap_or("")
                    .parse()
                    .map_err(|_| DiscoveryError::Invalid("invalid affinity dp_idx".into()))?;
                if !valid.contains(&(ip.clone(), port, dp))
                    || boots.get(&(ip.clone(), port)).map(String::as_str)
                        != Some(values.get(3).and_then(Option::as_deref).unwrap_or(""))
                {
                    stale_keys.push(key.clone());
                } else {
                    *tally.entry((ip, port, dp)).or_default() += 1;
                }
            }
        }
        for chunk in stale_keys.chunks(200) {
            let mut command = redis::cmd("DEL");
            command.arg(chunk);
            self.pool.query_command::<()>(command).await?;
        }
        if slots.is_empty() {
            let keys = self.pool.scan_async(&format!("{}*", self.prefix()), 200).await?;
            if !keys.is_empty() {
                let mut command=redis::cmd("DEL");command.arg(keys);self.pool.query_command::<()>(command).await?;
            }
        } else {
            let mut pipeline = redis::pipe();
            for slot in &slots {
                pipeline
                    .cmd("SET")
                    .arg(self.count_key(slot))
                    .arg(
                        tally
                            .get(&(slot.0.clone(), slot.1, slot.2))
                            .copied()
                            .unwrap_or(0),
                    )
                    .ignore();
            }
            self.pool.query_pipeline::<()>(pipeline).await?;
        }
        Ok(())
    }
    pub fn balance(&self, session: &str, count: i64) -> Result<Option<Vec<RouteAddress>>> {block_on(self.balance_async(session,count))}
    pub async fn balance_async(&self, session: &str, count: i64) -> Result<Option<Vec<RouteAddress>>> {
        self.balance_with_gc_async(session, count, None).await
    }
    pub async fn balance_with_gc_async(&self, session: &str, count: i64, gc_id: Option<&str>) -> Result<Option<Vec<RouteAddress>>> {
        self.balance_decision_async(session, count, None, gc_id).await
    }
    /// Read/revalidate an existing framework-owned affinity without running the
    /// service's policy. Assignment below still compares atomically in Redis.
    pub async fn existing_async(&self,session:&str,candidates:&[RoleRouteCandidate])->Result<Option<RouteAddress>> {
        Ok(self.existing_with_gc_async(session, candidates).await?.map(|(addr, _)| addr))
    }
    pub async fn existing_with_gc_async(&self,session:&str,candidates:&[RoleRouteCandidate])->Result<Option<(RouteAddress, Option<String>)>> {
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| {
            redis::Script::new(
                r#"local old=redis.call('HMGET',KEYS[1],'dest_ip','dest_port','dest_dp_idx','dest_boot_id','dest_gc_id')
            if not old[1] then return {0, ''} end
            for i,s in ipairs(cjson.decode(ARGV[1])) do
                if old[1]==s[1] and old[2]==tostring(s[2]) and old[3]==tostring(s[3]) and (old[4] or '')==s[5] then
                    redis.call('EXPIRE',KEYS[1],ARGV[2]);return {i, old[5] or ''}
                end
            end
            return {0, ''}"#,
            )
        });
        let slots=Self::candidate_addresses(candidates);
        let (index, gc_id): (usize, String) = self.pool.invoke_script(
            script,
            vec![self.session_key(session)],
            vec![Self::encoded_candidates(candidates)?, self.session_ttl.to_string()],
        ).await?;
        if index == 0 {
            Ok(None)
        } else {
            let addr = slots
                .get(index - 1)
                .cloned()
                .ok_or_else(|| DiscoveryError::Invalid("invalid affinity target".into()))?;
            Ok(Some((addr, (!gc_id.is_empty()).then_some(gc_id))))
        }
    }
    /// Revalidate an existing affinity binding, refresh its TTL, and record
    /// `dest_gc_id` when a non-empty `gc_id` is provided so converging edges of
    /// the same request cannot migrate to a different DP replica.
    pub async fn touch_existing_gc_async(
        &self,
        session: &str,
        candidates: &[RoleRouteCandidate],
        gc_id: Option<&str>,
    ) -> Result<Option<RouteAddress>> {
        self.touch_existing_gc_with_tokens_async(session, candidates, gc_id, 0).await
    }
    pub async fn touch_existing_gc_with_tokens_async(
        &self,
        session: &str,
        candidates: &[RoleRouteCandidate],
        gc_id: Option<&str>,
        prompt_tokens: usize,
    ) -> Result<Option<RouteAddress>> {
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| {
            redis::Script::new(
                r#"local old=redis.call('HMGET',KEYS[1],'dest_ip','dest_port','dest_dp_idx','dest_boot_id','dest_gc_id')
            if not old[1] then return 0 end
            local gc_id = ARGV[3] or ''
            local prompt_tokens = tonumber(ARGV[4]) or 0
            for i,s in ipairs(cjson.decode(ARGV[1])) do
                if old[1]==s[1] and old[2]==tostring(s[2]) and old[3]==tostring(s[3]) and (old[4] or '')==s[5] then
                    if gc_id ~= '' and (old[5] or '') ~= gc_id then
                        redis.call('HSET', KEYS[1], 'dest_gc_id', gc_id)
                    end
                    if prompt_tokens > 0 then
                        redis.call('HSET', KEYS[1], 'last_prompt_tokens', tostring(prompt_tokens))
                    end
                    redis.call('EXPIRE',KEYS[1],ARGV[2]);return i
                end
            end
            return 0"#,
            )
        });
        let slots = Self::candidate_addresses(candidates);
        let index: usize = self.pool.invoke_script(script, vec![self.session_key(session)], vec![Self::encoded_candidates(candidates)?, self.session_ttl.to_string(), gc_id.unwrap_or("").to_owned(), prompt_tokens.to_string()]).await?;
        if index == 0 { Ok(None) } else { slots.get(index - 1).cloned().map(Some).ok_or_else(|| DiscoveryError::Invalid("invalid affinity target".into())) }
    }
    /// Pure read-only check for an existing valid Redis affinity binding.
    /// Unlike `existing_async`, performs no `EXPIRE` or other writes so deferred-commit
    /// evaluations never mutate Redis state until explicitly committed.
    pub async fn peek_existing_async(
        &self,
        session: &str,
        candidates: &[RoleRouteCandidate],
    ) -> Result<Option<RouteAddress>> {
        Ok(self.peek_existing_with_gc_async(session, candidates).await?.map(|(addr, _)| addr))
    }
    pub async fn peek_existing_with_gc_async(
        &self,
        session: &str,
        candidates: &[RoleRouteCandidate],
    ) -> Result<Option<(RouteAddress, Option<String>)>> {
        if candidates.is_empty() {
            return Ok(None);
        }
        let mut command = redis::cmd("HMGET");
        command
            .arg(self.session_key(session))
            .arg(&["dest_ip", "dest_port", "dest_dp_idx", "dest_boot_id", "dest_gc_id"]);
        let values: Vec<Option<String>> = self.pool.query_command(command).await?;
        let Some(dest_ip) = values.first().and_then(Clone::clone) else {
            return Ok(None);
        };
        let Ok(dest_port) = values
            .get(1)
            .and_then(Option::as_deref)
            .unwrap_or("")
            .parse::<i64>()
        else {
            return Ok(None);
        };
        let Ok(dest_dp) = values
            .get(2)
            .and_then(Option::as_deref)
            .unwrap_or("")
            .parse::<i64>()
        else {
            return Ok(None);
        };
        let dest_boot = values.get(3).and_then(Option::as_deref).unwrap_or("");
        let dest_gc_id = values
            .get(4)
            .and_then(Option::as_deref)
            .filter(|value| !value.is_empty())
            .map(str::to_owned);
        Ok(candidates.iter().find_map(|candidate| {
            if candidate.ip == dest_ip
                && candidate.port == dest_port
                && candidate.dp_idx == dest_dp
                && candidate.boot_id == dest_boot
            {
                Some((
                    (
                        candidate.ip.clone(),
                        candidate.port,
                        candidate.dp_idx,
                        candidate.ipc_path.clone(),
                    ),
                    dest_gc_id.clone(),
                ))
            } else {
                None
            }
        }))
    }
    /// Pure read-only preview of `balance_async` when scheduling is disabled and
    /// `save_decision == false`. Reads existing binding and least-session counts
    /// without mutating Redis.
    pub async fn peek_balance_async(
        &self,
        session: &str,
        count: i64,
    ) -> Result<Option<Vec<RouteAddress>>> {
        let topology_guard = self.update.lock_async().await;
        if count != 1 {
            return Err(DiscoveryError::Invalid(
                "KeyedLoadBalanceStrategy only supports count==1".into(),
            ));
        }
        let slots = self
            .slots
            .read()
            .map_err(|_| DiscoveryError::Poisoned)?
            .clone();
        let boots = self
            .boots
            .read()
            .map_err(|_| DiscoveryError::Poisoned)?
            .clone();
        drop(topology_guard);
        if slots.is_empty() {
            return Ok(None);
        }
        let mut pipeline = redis::pipe();
        pipeline
            .cmd("HMGET")
            .arg(self.session_key(session))
            .arg(&["dest_ip", "dest_port", "dest_dp_idx", "dest_boot_id"]);
        for slot in slots.iter() {
            pipeline.cmd("GET").arg(self.count_key(slot));
        }
        let (existing_vals, count_vals): (Vec<Option<String>>, Vec<Option<String>>) = {
            let raw: Vec<redis::Value> = self.pool.query_pipeline(pipeline).await?;
            let mut iter = raw.into_iter();
            let first = iter
                .next()
                .ok_or_else(|| DiscoveryError::Invalid("missing HMGET response".into()))?;
            let existing: Vec<Option<String>> = redis::from_redis_value(&first)?;
            let mut counts = Vec::with_capacity(slots.len());
            for item in iter {
                counts.push(redis::from_redis_value::<Option<String>>(&item)?);
            }
            (existing, counts)
        };
        if let (Some(dest_ip), Some(port_str), Some(dp_str)) = (
            existing_vals.first().and_then(Option::as_deref),
            existing_vals.get(1).and_then(Option::as_deref),
            existing_vals.get(2).and_then(Option::as_deref),
        ) {
            if let (Ok(dest_port), Ok(dest_dp)) = (port_str.parse::<i64>(), dp_str.parse::<i64>()) {
                let dest_boot = existing_vals.get(3).and_then(Option::as_deref).unwrap_or("");
                if let Some(matched) = slots.iter().find(|slot| {
                    slot.0 == dest_ip
                        && slot.1 == dest_port
                        && slot.2 == dest_dp
                        && boots
                            .get(&(slot.0.clone(), slot.1))
                            .map(String::as_str)
                            .unwrap_or("")
                            == dest_boot
                }) {
                    return Ok(Some(vec![matched.clone()]));
                }
            }
        }
        let mut best_idx = 0usize;
        let mut min_count = count_vals
            .first()
            .and_then(Option::as_deref)
            .and_then(|raw| raw.parse::<i64>().ok())
            .unwrap_or(0);
        let mut best_label = format!("{}:{}:{}", slots[0].0, slots[0].1, slots[0].2);
        for (idx, slot) in slots.iter().enumerate().skip(1) {
            let cnt = count_vals
                .get(idx)
                .and_then(Option::as_deref)
                .and_then(|raw| raw.parse::<i64>().ok())
                .unwrap_or(0);
            let label = format!("{}:{}:{}", slot.0, slot.1, slot.2);
            if cnt < min_count || (cnt == min_count && label < best_label) {
                best_idx = idx;
                min_count = cnt;
                best_label = label;
            }
        }
        Ok(Some(vec![slots[best_idx].clone()]))
    }
    pub async fn balance_policy_async(&self,session:&str,count:i64,target:&RoleRouteCandidate,candidates:&[RoleRouteCandidate])->Result<Option<Vec<RouteAddress>>> {
        self.balance_policy_override_async(session,count,target,candidates,false).await
    }
    pub async fn balance_policy_override_async(&self,session:&str,count:i64,target:&RoleRouteCandidate,candidates:&[RoleRouteCandidate],force_override:bool)->Result<Option<Vec<RouteAddress>>> {
        self.balance_policy_override_with_gc_async(session, count, target, candidates, force_override, None).await
    }
    pub async fn balance_policy_override_with_gc_async(&self,session:&str,count:i64,target:&RoleRouteCandidate,candidates:&[RoleRouteCandidate],force_override:bool,gc_id:Option<&str>)->Result<Option<Vec<RouteAddress>>> {
        self.balance_policy_override_with_gc_and_tokens_async(session, count, target, candidates, force_override, gc_id, 0).await
    }
    pub async fn balance_policy_override_with_gc_and_tokens_async(&self,session:&str,count:i64,target:&RoleRouteCandidate,candidates:&[RoleRouteCandidate],force_override:bool,gc_id:Option<&str>,prompt_tokens:usize)->Result<Option<Vec<RouteAddress>>> {
        let (slots,encoded,preferred)=Self::policy_assignment(target,candidates)?;
        self.assign_async(session,count,&slots,encoded,Some(preferred),force_override,gc_id,prompt_tokens).await
    }
    fn policy_assignment(target:&RoleRouteCandidate,candidates:&[RoleRouteCandidate])->Result<(Vec<RouteAddress>,String,usize)> {
        let preferred=candidates.iter().position(|candidate|candidate==target)
            .ok_or_else(||DiscoveryError::Invalid("load balance selected an unknown target".into()))?;
        Ok((Self::candidate_addresses(candidates),Self::encoded_candidates(candidates)?,preferred))
    }
    fn candidate_addresses(candidates:&[RoleRouteCandidate])->Vec<RouteAddress> {
        candidates.iter().map(|c|(c.ip.clone(),c.port,c.dp_idx,c.ipc_path.clone())).collect()
    }
    fn encoded_candidates(candidates:&[RoleRouteCandidate])->Result<String> {
        serde_json::to_string(&candidates.iter().map(|c|(&c.ip,c.port,c.dp_idx,&c.ipc_path,&c.boot_id)).collect::<Vec<_>>())
            .map_err(|error|DiscoveryError::Invalid(error.to_string()))
    }
    async fn balance_decision_async(&self,session:&str,count:i64,preferred:Option<usize>,gc_id:Option<&str>)->Result<Option<Vec<RouteAddress>>> {
        self.balance_decision_with_tokens_async(session, count, preferred, gc_id, 0).await
    }
    async fn balance_decision_with_tokens_async(&self,session:&str,count:i64,preferred:Option<usize>,gc_id:Option<&str>,prompt_tokens:usize)->Result<Option<Vec<RouteAddress>>> {
        let topology_guard=self.update.lock_async().await;
        if count != 1 {
            return Err(DiscoveryError::Invalid(
                "KeyedLoadBalanceStrategy only supports count==1".into(),
            ));
        }
        let slots = self
            .slots
            .read()
            .map_err(|_| DiscoveryError::Poisoned)?
            .clone();
        let encoded=self.encoded_slots(&slots)?;
        drop(topology_guard);
        self.assign_async(session,count,&slots,encoded,preferred,false,gc_id,prompt_tokens).await
    }
    async fn assign_async(&self,session:&str,count:i64,slots:&[RouteAddress],encoded:String,preferred:Option<usize>,force_override:bool,gc_id:Option<&str>,prompt_tokens:usize)->Result<Option<Vec<RouteAddress>>> {
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| redis::Script::new(ASSIGN_AFFINITY));
        if count!=1 {return Err(DiscoveryError::Invalid("keyed selection requires count=1".into()));}
        if preferred.is_some_and(|index|index>=slots.len()) {return Err(DiscoveryError::Invalid("load balance selected an unknown slot".into()));}
        let mut keys = Vec::with_capacity(slots.len() + 1);
        keys.push(self.session_key(session));
        for slot in slots.iter() {
            keys.push(self.count_key(slot));
        }
        let args = vec![
            self.session_ttl.to_string(),
            encoded,
            self.prefix(),
            preferred.map_or(0, |index| index + 1).to_string(),
            if force_override { "1".to_owned() } else { "0".to_owned() },
            gc_id.unwrap_or("").to_owned(),
            prompt_tokens.to_string(),
        ];
        let selected:usize=self.pool.invoke_script(script, keys, args).await?;
        if selected == 0 {
            Ok(None)
        } else {
            Ok(Some(vec![slots
                .get(selected - 1)
                .ok_or_else(|| {
                    DiscoveryError::Invalid("affinity script selected invalid slot".into())
                })?
                .clone()]))
        }
    }
    pub fn release_session(&self, session: &str) -> Result<()> {block_on(self.release_session_async(session))}
    pub async fn release_session_async(&self, session: &str) -> Result<()> {
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| redis::Script::new(RELEASE_AFFINITY));
        self.pool.invoke_script::<i64>(
            script,
            vec![self.session_key(session)],
            vec![self.prefix()],
        ).await?;
        Ok(())
    }
}

struct KeyedAffinityCommitAction {
    strategy: KeyedLoadBalanceStrategy,
    session_key: String,
    count: i64,
    preferred: Option<RoleRouteCandidate>,
    candidates: Vec<RoleRouteCandidate>,
    force_override: bool,
    existing_only: bool,
    gc_id: Option<String>,
    prompt_tokens: usize,
}

impl RouteCommitAction for KeyedAffinityCommitAction {
    fn kind(&self) -> &'static str {
        "keyed_session_affinity"
    }

    fn commit_async(&self) -> BalanceFuture<'_, ()> {
        Box::pin(async move {
            if self.existing_only {
                if self
                    .strategy
                    .touch_existing_gc_with_tokens_async(
                        &self.session_key,
                        &self.candidates,
                        self.gc_id.as_deref(),
                        self.prompt_tokens,
                    )
                    .await?
                    .is_some()
                {
                    return Ok(());
                }
            }
            if let Some(target) = &self.preferred {
                let _ = self
                    .strategy
                    .balance_policy_override_with_gc_and_tokens_async(
                        &self.session_key,
                        self.count,
                        target,
                        &self.candidates,
                        self.force_override,
                        self.gc_id.as_deref(),
                        self.prompt_tokens,
                    )
                    .await?;
            } else {
                let _ = self
                    .strategy
                    .balance_decision_with_tokens_async(
                        &self.session_key,
                        self.count,
                        None,
                        self.gc_id.as_deref(),
                        self.prompt_tokens,
                    )
                    .await?;
            }
            Ok(())
        })
    }
}

impl LoadBalanceStrategy for KeyedLoadBalanceStrategy {
    fn strategy_name(&self) -> &'static str {
        "keyed"
    }

    fn is_keyed(&self) -> bool {
        true
    }

    fn update_role_async<'a>(&'a self, replicas: &'a IndexMap<String, RoleMeta>) -> BalanceFuture<'a, ()> {
        Box::pin(async move { self.update_role_async(replicas).await })
    }

    fn existing_async<'a>(
        &'a self,
        session_key: &'a str,
        candidates: &'a [RoleRouteCandidate],
        save_decision: bool,
    ) -> BalanceFuture<'a, Option<RouteAddress>> {
        Box::pin(async move {
            if save_decision {
                KeyedLoadBalanceStrategy::existing_async(self, session_key, candidates).await
            } else {
                self.peek_existing_async(session_key, candidates).await
            }
        })
    }

    fn existing_with_gc_async<'a>(
        &'a self,
        session_key: &'a str,
        candidates: &'a [RoleRouteCandidate],
        save_decision: bool,
    ) -> BalanceFuture<'a, Option<(RouteAddress, Option<String>)>> {
        Box::pin(async move {
            if save_decision {
                KeyedLoadBalanceStrategy::existing_with_gc_async(self, session_key, candidates).await
            } else {
                self.peek_existing_with_gc_async(session_key, candidates).await
            }
        })
    }

    fn pin_existing_gc_async<'a>(
        &'a self,
        session_key: &'a str,
        candidates: &'a [RoleRouteCandidate],
        gc_id: Option<&'a str>,
    ) -> BalanceFuture<'a, ()> {
        Box::pin(async move {
            let _ = self.touch_existing_gc_async(session_key, candidates, gc_id).await?;
            Ok(())
        })
    }

    fn pin_existing_gc_with_tokens_async<'a>(
        &'a self,
        session_key: &'a str,
        candidates: &'a [RoleRouteCandidate],
        gc_id: Option<&'a str>,
        prompt_tokens: usize,
    ) -> BalanceFuture<'a, ()> {
        Box::pin(async move {
            let _ = self
                .touch_existing_gc_with_tokens_async(session_key, candidates, gc_id, prompt_tokens)
                .await?;
            Ok(())
        })
    }

    fn select_async<'a>(&'a self, request: BalanceSelectionRequest<'a>) -> BalanceFuture<'a, BalanceSelectionOutcome> {
        Box::pin(async move {
            if let Some(target) = request.preferred {
                if request.save_decision {
                    let selected = self
                        .balance_policy_override_with_gc_and_tokens_async(
                            request.session_key,
                            request.count,
                            target,
                            request.candidates,
                            request.force_override,
                            request.gc_id,
                            request.prompt_tokens,
                        )
                        .await?;
                    Ok(BalanceSelectionOutcome {
                        selected,
                        pending_commit: None,
                    })
                } else {
                    if request.count != 1 {
                        return Err(DiscoveryError::Invalid(
                            "keyed selection requires count=1".into(),
                        ));
                    }
                    let (slots, _, preferred_idx) =
                        Self::policy_assignment(target, request.candidates)?;
                    let chosen = slots
                        .get(preferred_idx)
                        .cloned()
                        .ok_or_else(|| {
                            DiscoveryError::Invalid("load balance selected an unknown slot".into())
                        })?;
                    let action: Arc<dyn RouteCommitAction> = Arc::new(KeyedAffinityCommitAction {
                        strategy: self.clone(),
                        session_key: request.session_key.to_owned(),
                        count: request.count,
                        preferred: Some(target.clone()),
                        candidates: request.candidates.to_vec(),
                        force_override: request.force_override,
                        existing_only: false,
                        gc_id: request.gc_id.map(str::to_owned),
                        prompt_tokens: request.prompt_tokens,
                    });
                    Ok(BalanceSelectionOutcome {
                        selected: Some(vec![chosen]),
                        pending_commit: Some(action),
                    })
                }
            } else if request.save_decision {
                let selected = self
                    .balance_decision_with_tokens_async(
                        request.session_key,
                        request.count,
                        None,
                        request.gc_id,
                        request.prompt_tokens,
                    )
                    .await?;
                Ok(BalanceSelectionOutcome {
                    selected,
                    pending_commit: None,
                })
            } else {
                let selected = self
                    .peek_balance_async(request.session_key, request.count)
                    .await?;
                let preferred = selected.as_ref().and_then(|items| items.first()).and_then(|addr| {
                    request.candidates.iter().find(|cand| {
                        cand.ip == addr.0 && cand.port == addr.1 && cand.dp_idx == addr.2
                    })
                });
                let pending_commit: Option<Arc<dyn RouteCommitAction>> = selected
                    .as_ref()
                    .filter(|items| !items.is_empty())
                    .map(|_| {
                        Arc::new(KeyedAffinityCommitAction {
                            strategy: self.clone(),
                            session_key: request.session_key.to_owned(),
                            count: request.count,
                            preferred: preferred.cloned(),
                            candidates: request.candidates.to_vec(),
                            force_override: false,
                            existing_only: false,
                            gc_id: request.gc_id.map(str::to_owned),
                            prompt_tokens: request.prompt_tokens,
                        }) as Arc<dyn RouteCommitAction>
                    });
                Ok(BalanceSelectionOutcome {
                    selected,
                    pending_commit,
                })
            }
        })
    }

    fn commit_existing_action(
        &self,
        session_key: &str,
        target: &RoleRouteCandidate,
        candidates: &[RoleRouteCandidate],
        force_override: bool,
        gc_id: Option<&str>,
    ) -> Option<Arc<dyn RouteCommitAction>> {
        self.commit_existing_action_with_tokens(session_key, target, candidates, force_override, gc_id, 0)
    }

    fn commit_existing_action_with_tokens(
        &self,
        session_key: &str,
        target: &RoleRouteCandidate,
        candidates: &[RoleRouteCandidate],
        force_override: bool,
        gc_id: Option<&str>,
        prompt_tokens: usize,
    ) -> Option<Arc<dyn RouteCommitAction>> {
        Some(Arc::new(KeyedAffinityCommitAction {
            strategy: self.clone(),
            session_key: session_key.to_owned(),
            count: 1,
            preferred: Some(target.clone()),
            candidates: candidates.to_vec(),
            force_override,
            existing_only: true,
            gc_id: gc_id.map(str::to_owned),
            prompt_tokens,
        }))
    }
}

pub(super) fn build_default_strategy(
    ctx: &StrategyBuildContext<'_>,
    custom_factories: &std::collections::HashMap<String, LoadBalanceStrategyFactory>,
) -> Result<Arc<dyn LoadBalanceStrategy>> {
    if let Some(custom_name) = ctx.spec.custom_name() {
        let factory = custom_factories.get(custom_name).ok_or_else(|| {
            DiscoveryError::Invalid(format!(
                "unregistered custom load balance strategy {custom_name:?}"
            ))
        })?;
        return factory(ctx);
    }
    let strategy: Arc<dyn LoadBalanceStrategy> = match ctx.spec {
        LoadBalanceSpec::Broadcast => Arc::new(BroadcastLoadBalanceStrategy::default()),
        spec if spec.is_keyed() => Arc::new(KeyedLoadBalanceStrategy::new_in(
            ctx.role.into(),
            ctx.interface.into(),
            ctx.pool.clone(),
            ctx.key_space,
            ctx.resolved_session_ttl_seconds() as f64,
        )),
        _ => Arc::new(RoundRobinLoadBalanceStrategy::default()),
    };
    Ok(strategy)
}

#[cfg(test)]
mod policy_snapshot_tests {
    use super::*;
    #[test]
    fn policy_assignment_uses_full_snapshot_identity_and_rejects_restarted_target() {
        let target=RoleRouteCandidate {role:"r".into(),instance_id:"i".into(),boot_id:"old".into(),ip:"127.0.0.1".into(),port:10,dp_idx:1,ipc_path:None};
        let snapshot=vec![target.clone()];
        let mut replacement=target.clone();replacement.boot_id="new".into();
        // The same address/DP in a newer topology cannot stand in for the decision.
        assert!(KeyedLoadBalanceStrategy::policy_assignment(&target,&[replacement]).is_err());
        let (slots,wire,index)=KeyedLoadBalanceStrategy::policy_assignment(&target,&snapshot).unwrap();
        assert_eq!(slots[index],("127.0.0.1".into(),10,1,None));
        let wire:serde_json::Value=serde_json::from_str(&wire).unwrap();
        assert_eq!(wire[index][4],"old");
    }

    #[test]
    fn keyed_session_force_override_atomically_switches_target_and_counts_in_redis() {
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

        let pool = RedisPool::new(&url, 4).unwrap();
        let keyed = KeyedLoadBalanceStrategy::new("llm_prefill".into(), String::new(), pool, 60.0);
        let cand_a = RoleRouteCandidate {
            role: "llm_prefill".into(),
            instance_id: "p0".into(),
            boot_id: "b0".into(),
            ip: "10.0.0.1".into(),
            port: 10001,
            dp_idx: 0,
            ipc_path: None,
        };
        let cand_b = RoleRouteCandidate {
            role: "llm_prefill".into(),
            instance_id: "p1".into(),
            boot_id: "b1".into(),
            ip: "10.0.0.2".into(),
            port: 10002,
            dp_idx: 0,
            ipc_path: None,
        };
        let candidates = vec![cand_a.clone(), cand_b.clone()];
        block_on(async {
            let r1 = keyed
                .balance_policy_async("sess-1", 1, &cand_a, &candidates)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(r1[0].0, "10.0.0.1");

            let r2 = keyed
                .balance_policy_override_async("sess-1", 1, &cand_b, &candidates, false)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(r2[0].0, "10.0.0.1");

            let r3 = keyed
                .balance_policy_override_async("sess-1", 1, &cand_b, &candidates, true)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(r3[0].0, "10.0.0.2");
        });
        let mut conn = redis::Client::open(url.as_str())
            .unwrap()
            .get_connection()
            .unwrap();
        let bound_ip: String = redis::cmd("HGET")
            .arg("omni:lb:sess:llm_prefill::sess-1")
            .arg("dest_ip")
            .query(&mut conn)
            .unwrap();
        assert_eq!(bound_ip, "10.0.0.2");
        let cnt_a: i64 = redis::cmd("GET")
            .arg("omni:lb:sess_cnt:llm_prefill::10.0.0.1:10001:0")
            .query(&mut conn)
            .unwrap();
        let cnt_b: i64 = redis::cmd("GET")
            .arg("omni:lb:sess_cnt:llm_prefill::10.0.0.2:10002:0")
            .query(&mut conn)
            .unwrap();
        assert_eq!(cnt_a, 0);
        assert_eq!(cnt_b, 1);

        // Same gc_id must refuse mid-request override so converging fan-in edges
        // never split an activation across different DP replicas; a new gc_id
        // (next turn) may still migrate cleanly under overload.
        block_on(async {
            let r4 = keyed
                .balance_policy_override_with_gc_async("sess-gc", 1, &cand_a, &candidates, false, Some("gc-1"))
                .await
                .unwrap()
                .unwrap();
            assert_eq!(r4[0].0, "10.0.0.1");
            let r5 = keyed
                .balance_policy_override_with_gc_async("sess-gc", 1, &cand_b, &candidates, true, Some("gc-1"))
                .await
                .unwrap()
                .unwrap();
            assert_eq!(r5[0].0, "10.0.0.1", "same gc_id must stay pinned across converging edges");
            let r6 = keyed
                .balance_policy_override_with_gc_async("sess-gc", 1, &cand_b, &candidates, true, Some("gc-2"))
                .await
                .unwrap()
                .unwrap();
            assert_eq!(r6[0].0, "10.0.0.2", "new gc_id turn may migrate under overload");
            // Turn 3 keeps existing binding on cand_b via touch_existing_gc_async;
            // second converging edge of gc-3 must stay pinned to cand_b even under overload.
            let touched = keyed
                .touch_existing_gc_async("sess-gc", &candidates, Some("gc-3"))
                .await
                .unwrap()
                .unwrap();
            assert_eq!(touched.0, "10.0.0.2");
            let (_, bound_gc) = keyed
                .peek_existing_with_gc_async("sess-gc", &candidates)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(bound_gc.as_deref(), Some("gc-3"));
            let r7 = keyed
                .balance_policy_override_with_gc_async("sess-gc", 1, &cand_a, &candidates, true, Some("gc-3"))
                .await
                .unwrap()
                .unwrap();
            assert_eq!(r7[0].0, "10.0.0.2", "touched existing binding must pin same gc_id");
        });
    }
}
