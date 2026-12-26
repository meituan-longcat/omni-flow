//! Native Rust `entry.cache_route` forward implementation.
//!
//! Runs directly on the Rust control/data-flow async path with zero Python/GIL roundtrips.
//! Uses the generic Control Flow role-group routing interface (`evaluate_role_group_route_async`)
//! so each target role executes its own declared `_interface_loadbalance` policy, while derived
//! Entry routing policies (`RouteDispatchPolicy`) decide whether to keep the primary joint chain
//! or perform secondary dispatch to a secondary role and re-bind `GlobalParameters` pub/sub.
use blake2::{
    digest::{Update, VariableOutput},
    Blake2bVar,
};
use omni_flow_control::{
    discovery::{
        balance::LoadBalanceSpec,
        load::{SchedulingConfig, SecondaryDispatchConfig},
        registry::{
            deterministic_route_seed_from_str, RoleGroupRouteEvaluation, RoleRouteEvaluation,
            RouteAffinityContext, ServiceRegistry,
        },
    },
    execution::{
        invocation::ForwardInvocation,
        registry::{AsyncEmit, ForwardFuture},
        Forward,
    },
    extensions::ExecutionContract,
    graph::compiler::CompiledGraph,
    runtime::models::{ActivationPayload, Fields},
    Error, Result,
};
use omni_flow_data_flow_v2::{
    global_param::metadata::redis::RoleAffinityHit,
    sdk::output::{self, OutputBridge},
};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

fn invalid(message: impl std::fmt::Display) -> Error {
    Error::Protocol(message.to_string())
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct CacheRouteConfig {
    pub namespace: String,
    pub primary_interface: String,
    pub secondary_interface: String,
    pub downstream_interface: String,
    pub short_prefill_role: String,
    pub long_prefill_role: Option<String>,
    pub decode_role: String,
    pub global_parameter: String,
    pub parameter: String,
    pub revision: String,
    pub schema: String,
    pub component: String,
    pub page_tokens: usize,
    pub macro_page_tokens: usize,
    pub session_routing_enabled: bool,
    pub top_k: usize,
    pub probe_timeout_ms: u64,
    pub short_max_uncached_tokens: usize,
    pub warm_hit_ratio_threshold: f64,
    pub route_policy_implementation: Option<String>,
    #[serde(default)]
    pub primary_load_balance: Option<LoadBalanceSpec>,
    #[serde(default)]
    pub secondary_load_balance: Option<LoadBalanceSpec>,
    #[serde(default)]
    pub downstream_load_balance: Option<LoadBalanceSpec>,
    /// Whether secondary producer emits reverse cold-tier feedback (`upstream` / `below_l1`)
    /// to the evaluated primary target. `None` auto-resolves from the compiled graph's
    /// `GlobalParameters.topology` (`secondary -> primary` declared as `upstream` / `reverse`).
    #[serde(default)]
    pub secondary_feedback_to_primary: Option<bool>,
    /// Modality metadata resolution mode:
    /// - `"auto"` (default): reuse upstream encoder `inspect_meta` outputs when present;
    ///   otherwise compute `(modality_hash_id, modality_token_len)` locally in Rust when
    ///   `media_layout` is configured.
    /// - `"encoder_inspect"`: require upstream encoder metadata.
    /// - `"local_rust"`: compute `(modality_hash_id, modality_token_len)` locally in Rust
    ///   from image headers + `media_layout` with zero `inspect_meta` RPC hop.
    #[serde(default = "default_modality_meta_mode")]
    pub modality_meta_mode: String,
    #[serde(default)]
    pub media_layout: Option<omni_flow_compute_entry::media_layout::MediaLayoutSpec>,
}

fn default_modality_meta_mode() -> String {
    "auto".into()
}

impl Default for CacheRouteConfig {
    fn default() -> Self {
        Self {
            namespace: "dfv2-default".into(),
            primary_interface: "generate".into(),
            secondary_interface: "generate".into(),
            downstream_interface: "generate".into(),
            short_prefill_role: "llm_prefill".into(),
            long_prefill_role: Some("llm_prefill_long".into()),
            decode_role: "llm".into(),
            global_parameter: "kv_cache".into(),
            parameter: "kv_cache".into(),
            revision: String::new(),
            schema: "native-paged-v2".into(),
            component: "*".into(),
            page_tokens: omni_flow_control::hyperparams::discovery::CACHE_ROUTE_DEFAULT_PAGE_TOKENS,
            macro_page_tokens: 0,
            session_routing_enabled: true,
            top_k: omni_flow_control::hyperparams::discovery::CACHE_AFFINITY_TOP_K,
            probe_timeout_ms: omni_flow_control::hyperparams::discovery::CACHE_ROUTE_PROBE_TIMEOUT_MS,
            short_max_uncached_tokens:
                omni_flow_control::hyperparams::discovery::CACHE_SHORT_MAX_UNCACHED_TOKENS,
            warm_hit_ratio_threshold:
                omni_flow_control::hyperparams::discovery::CACHE_WARM_HIT_RATIO_THRESHOLD,
            route_policy_implementation: None,
            primary_load_balance: None,
            secondary_load_balance: None,
            downstream_load_balance: None,
            secondary_feedback_to_primary: None,
            modality_meta_mode: default_modality_meta_mode(),
            media_layout: None,
        }
    }
}

impl CacheRouteConfig {
    fn logical_global_parameter(&self) -> &str {
        if !self.global_parameter.is_empty() {
            return &self.global_parameter;
        }
        self.parameter
            .rsplit_once(':')
            .map(|(_, suffix)| suffix)
            .unwrap_or(&self.parameter)
    }

    fn lookup_graph_load_balance(
        compiled_graphs: &HashMap<String, Arc<CompiledGraph>>,
        role: &str,
        interface: &str,
    ) -> Option<LoadBalanceSpec> {
        if role.is_empty() || interface.is_empty() {
            return None;
        }
        let node_key = format!("{role}.interface.{interface}");
        for plan in compiled_graphs.values() {
            if let Some(node) = plan.interface_nodes.get(&node_key) {
                if let Ok(spec) = LoadBalanceSpec::from_strategy_info(node.load_balance.as_ref()) {
                    return Some(spec);
                }
            }
        }
        None
    }

    fn lookup_graph_reverse_feedback(
        compiled_graphs: &HashMap<String, Arc<CompiledGraph>>,
        secondary_role: &str,
        secondary_interface: &str,
        logical_global_parameter: &str,
        primary_role: &str,
    ) -> bool {
        if secondary_role.is_empty()
            || secondary_interface.is_empty()
            || primary_role.is_empty()
            || secondary_role == primary_role
            || logical_global_parameter.is_empty()
        {
            return false;
        }
        let node_key = format!("{secondary_role}.interface.{secondary_interface}");
        for plan in compiled_graphs.values() {
            if plan.interface_nodes.contains_key(&node_key) {
                let directions =
                    plan.parameter_preload_directions(&node_key, logical_global_parameter);
                if directions.get(primary_role).map(String::as_str) == Some("reverse") {
                    return true;
                }
            }
        }
        false
    }

    pub fn resolve_load_balance_specs(
        &mut self,
        compiled_graphs: &HashMap<String, Arc<CompiledGraph>>,
    ) {
        if self.primary_load_balance.is_none() {
            self.primary_load_balance = Self::lookup_graph_load_balance(
                compiled_graphs,
                &self.short_prefill_role,
                &self.primary_interface,
            );
        }
        if self.secondary_load_balance.is_none() {
            if let Some(secondary_role) = self.long_prefill_role.as_deref() {
                self.secondary_load_balance = Self::lookup_graph_load_balance(
                    compiled_graphs,
                    secondary_role,
                    &self.secondary_interface,
                );
            }
        }
        if self.downstream_load_balance.is_none() && !self.decode_role.is_empty() {
            self.downstream_load_balance = Self::lookup_graph_load_balance(
                compiled_graphs,
                &self.decode_role,
                &self.downstream_interface,
            );
        }
        if self.secondary_feedback_to_primary.is_none() {
            if let Some(secondary_role) = self.long_prefill_role.as_deref() {
                self.secondary_feedback_to_primary = Some(Self::lookup_graph_reverse_feedback(
                    compiled_graphs,
                    secondary_role,
                    &self.secondary_interface,
                    self.logical_global_parameter(),
                    &self.short_prefill_role,
                ));
            }
        }
    }

    pub fn effective_secondary_feedback_to_primary(&self) -> bool {
        self.secondary_feedback_to_primary.unwrap_or(false)
    }

    fn primary_lb(&self) -> LoadBalanceSpec {
        self.primary_load_balance
            .clone()
            .unwrap_or(LoadBalanceSpec::RoundRobin)
    }

    fn secondary_lb(&self) -> LoadBalanceSpec {
        self.secondary_load_balance
            .clone()
            .unwrap_or(LoadBalanceSpec::RoundRobin)
    }

    fn downstream_lb(&self) -> LoadBalanceSpec {
        self.downstream_load_balance
            .clone()
            .unwrap_or(LoadBalanceSpec::RoundRobin)
    }
}

pub struct RouteDispatchContext<'a> {
    pub cfg: &'a CacheRouteConfig,
    pub discovery: Option<&'a ServiceRegistry>,
    pub scheduling: Option<Arc<SchedulingConfig>>,
    pub session_id: &'a str,
    pub request_key: &'a omni_flow_control::protocol::RequestKey,
    pub total_tokens: usize,
    pub by_role: &'a BTreeMap<String, Vec<RoleAffinityHit>>,
    pub affinity: Option<&'a RouteAffinityContext>,
}

#[derive(Clone, Debug)]
pub struct RouteDispatchOutcome {
    pub branch: &'static str,
    pub reason: String,
    pub selected_producer_role: String,
    pub primary_eval: Option<RoleRouteEvaluation>,
    pub selected_eval: Option<RoleRouteEvaluation>,
    pub downstream_eval: Option<RoleRouteEvaluation>,
    pub secondary_dispatched: bool,
    pub transfer_downstream_to_selected: bool,
    pub pinned_targets: Map<String, Value>,
    pub active_parameter_roles: Vec<String>,
    /// Explicit per-role directional subscription table emitted by the routing
    /// policy: `{ role_name: { "upstream": [...], "downstream": [...], "peers": [...] } }`.
    pub role_subscriptions: Map<String, Value>,
}

pub type RouteDispatchFuture<'a> = Pin<Box<dyn Future<Output = Result<RouteDispatchOutcome>> + Send + 'a>>;

/// Pluggable native Rust dispatch policy for Entry routing nodes.
///
/// Preserves OmniFlow's role-owned load-balance invariant: each target role
/// evaluates its own declared `_interface_loadbalance` via Control Flow's
/// `ServiceRegistry::evaluate_role_group_route_async`, while a derived policy
/// decides whether to retain the primary joint group or perform secondary
/// dispatch to an alternate producer role and re-bind `GlobalParameters` pub/sub.
pub trait RouteDispatchPolicy: Send + Sync {
    fn name(&self) -> &'static str;
    fn dispatch<'a>(&'a self, ctx: RouteDispatchContext<'a>) -> RouteDispatchFuture<'a>;
}

/// Inputs exposed to an extensible short/long branch decider inside
/// `SecondaryDispatchPolicy` so derived Rust policies can override ONLY the
/// branch-selection logic while inheriting joint role-group evaluation,
/// speculative rollback, unavailability fallback, and `GlobalParameters`
/// pub/sub wiring.
pub struct BranchDecisionInput<'a> {
    pub total_tokens: usize,
    pub by_role: &'a BTreeMap<String, Vec<RoleAffinityHit>>,
    pub short_role: &'a str,
    pub long_role: Option<&'a str>,
    pub primary_eval: Option<&'a RoleRouteEvaluation>,
    pub secondary_config: &'a SecondaryDispatchConfig,
    pub legacy_branch_routing: Option<&'a Map<String, Value>>,
}

pub trait BranchDecider: Send + Sync {
    fn decide(&self, input: &BranchDecisionInput<'_>) -> (&'static str, String);
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DefaultSecondaryBranchDecider;

impl BranchDecider for DefaultSecondaryBranchDecider {
    fn decide(&self, input: &BranchDecisionInput<'_>) -> (&'static str, String) {
        decide_secondary_dispatch(
            input.total_tokens,
            input.by_role,
            input.short_role,
            input.long_role,
            input.primary_eval,
            input.secondary_config,
            input.legacy_branch_routing,
        )
    }
}

/// Generic default policy: jointly evaluates only the primary producer + downstream
/// consumer chain without secondary dispatch.
pub struct PrimaryOnlyPolicy;

/// Derived secondary-dispatch policy:
/// 1. Jointly evaluates `(primary_role, downstream_role)` via Control Flow using
///    each role's own Cache-Aware `_interface_loadbalance` and live DP load.
/// 2. Inspects the primary evaluation's actual `matched_tokens`, `uncached_tokens`,
///    `hit_ratio`, and `busy_ratio` against `SchedulingConfig.secondary_dispatch`
///    (and optional extensible JSON rules).
/// 3. If secondary dispatch triggers, invokes `evaluate_role_group_route_async`
///    on `(secondary_role, downstream_role)` so the secondary producer runs its
///    own Cache-Aware policy and jointly binds the downstream consumer replica and
///    `GlobalParameters` pub/sub roster (or transfers downstream live evaluation to
///    the chosen producer when `transfer_downstream_route_to_selected == true`).
#[derive(Clone)]
pub struct SecondaryDispatchPolicy {
    decider: Arc<dyn BranchDecider>,
    last_primary_refresh_ms: Arc<AtomicU64>,
    last_secondary_refresh_ms: Arc<AtomicU64>,
}

impl Default for SecondaryDispatchPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl SecondaryDispatchPolicy {
    pub fn new() -> Self {
        Self::with_decider(Arc::new(DefaultSecondaryBranchDecider))
    }

    pub fn with_decider(decider: Arc<dyn BranchDecider>) -> Self {
        Self {
            decider,
            last_primary_refresh_ms: Arc::new(AtomicU64::new(0)),
            last_secondary_refresh_ms: Arc::new(AtomicU64::new(0)),
        }
    }

    fn try_claim_refresh_slot(slot: &AtomicU64, cooldown_ms: u64) -> bool {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let prev = slot.load(Ordering::Relaxed);
        if now_ms.saturating_sub(prev) < cooldown_ms {
            return false;
        }
        slot.compare_exchange(prev, now_ms, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
    }
}

fn candidate_to_pin_json(eval: &RoleRouteEvaluation) -> Value {
    json!({
        "role": eval.role,
        "instance_id": eval.selected.instance_id,
        "boot_id": eval.selected.boot_id,
        "ip": eval.selected.ip,
        "port": eval.selected.port,
        "dp_idx": eval.selected.dp_idx,
        "matched_tokens": eval.matched_tokens,
        "uncached_tokens": eval.uncached_tokens,
        "hit_ratio": eval.hit_ratio,
        "busy_ratio": eval.busy_ratio,
    })
}

fn effective_secondary_config(
    cfg: &CacheRouteConfig,
    scheduling: Option<&SchedulingConfig>,
) -> SecondaryDispatchConfig {
    let default_sec = SecondaryDispatchConfig::default();
    let default_cfg = CacheRouteConfig::default();
    let Some(sched) = scheduling else {
        let mut sec = default_sec;
        sec.max_primary_uncached_tokens = cfg.short_max_uncached_tokens;
        sec.min_primary_hit_ratio = cfg.warm_hit_ratio_threshold;
        return sec;
    };
    let mut sec = sched.secondary_dispatch.clone();
    let sec_uncached_is_default =
        sec.max_primary_uncached_tokens == default_sec.max_primary_uncached_tokens;
    let sec_hit_is_default =
        (sec.min_primary_hit_ratio - default_sec.min_primary_hit_ratio).abs() < f64::EPSILON;
    if sec_uncached_is_default {
        if sched.cache_affinity.short_max_uncached_tokens != default_cfg.short_max_uncached_tokens {
            sec.max_primary_uncached_tokens = sched.cache_affinity.short_max_uncached_tokens;
        } else if cfg.short_max_uncached_tokens != default_cfg.short_max_uncached_tokens {
            sec.max_primary_uncached_tokens = cfg.short_max_uncached_tokens;
        }
    }
    if sec_hit_is_default {
        if (sched.cache_affinity.warm_hit_ratio_threshold - default_cfg.warm_hit_ratio_threshold).abs()
            >= f64::EPSILON
        {
            sec.min_primary_hit_ratio = sched.cache_affinity.warm_hit_ratio_threshold;
        } else if (cfg.warm_hit_ratio_threshold - default_cfg.warm_hit_ratio_threshold).abs()
            >= f64::EPSILON
        {
            sec.min_primary_hit_ratio = cfg.warm_hit_ratio_threshold;
        }
    }
    if let Some(br) = sched.branch_routing.as_object() {
        if let Some(v) = br.get("short_max_uncached_tokens").and_then(Value::as_u64) {
            sec.max_primary_uncached_tokens = v as usize;
        }
        if let Some(v) = br.get("warm_hit_ratio_threshold").and_then(Value::as_f64) {
            sec.min_primary_hit_ratio = v;
        }
        if sec.rules.is_null() {
            if let Some(rules) = br.get("rules") {
                sec.rules = json!({
                    "default_branch": br.get("default_branch").cloned().unwrap_or_else(|| json!("short")),
                    "rules": rules,
                });
            }
        }
    }
    sec
}

fn build_pinned_targets(
    pin_evaluated: bool,
    transfer_downstream: bool,
    producer_eval: Option<&RoleRouteEvaluation>,
    downstream_eval: Option<&RoleRouteEvaluation>,
    eval_committed: bool,
) -> Map<String, Value> {
    let mut pinned = Map::new();
    if !pin_evaluated {
        return pinned;
    }
    if let Some(ev) = producer_eval {
        let mut pin = candidate_to_pin_json(ev);
        if eval_committed {
            if let Some(obj) = pin.as_object_mut() {
                obj.insert("eval_noted".into(), Value::Bool(true));
                obj.insert("eval_committed".into(), Value::Bool(true));
            }
        }
        pinned.insert(ev.role.clone(), pin);
    }
    if !transfer_downstream {
        if let Some(ev) = downstream_eval {
            let mut pin = candidate_to_pin_json(ev);
            if eval_committed {
                if let Some(obj) = pin.as_object_mut() {
                    obj.insert("eval_noted".into(), Value::Bool(true));
                    obj.insert("eval_committed".into(), Value::Bool(true));
                }
            }
            pinned.insert(ev.role.clone(), pin);
        }
    }
    pinned
}

fn role_sub_target_json(
    role: &str,
    eval: Option<&RoleRouteEvaluation>,
    pin_instance: bool,
    placement: Option<&str>,
) -> Value {
    let mut obj = Map::new();
    obj.insert("role".into(), Value::String(role.to_owned()));
    if pin_instance {
        if let Some(ev) = eval {
            obj.insert(
                "instance_id".into(),
                Value::String(ev.selected.instance_id.clone()),
            );
            obj.insert(
                "boot_id".into(),
                Value::String(ev.selected.boot_id.clone()),
            );
            obj.insert("ip".into(), Value::String(ev.selected.ip.clone()));
            obj.insert("port".into(), json!(ev.selected.port));
            obj.insert("dp_idx".into(), json!(ev.selected.dp_idx));
        }
    }
    if let Some(p) = placement {
        obj.insert("placement".into(), Value::String(p.to_owned()));
    }
    Value::Object(obj)
}

pub fn append_upstream_feedback_target(
    by_role: &mut Map<String, Value>,
    producer_role: &str,
    feedback_role: &str,
    feedback_eval: Option<&RoleRouteEvaluation>,
    pin_instance: bool,
    placement: &str,
) {
    if producer_role.is_empty() || feedback_role.is_empty() || producer_role == feedback_role {
        return;
    }
    let entry = by_role
        .entry(producer_role.to_owned())
        .or_insert_with(|| json!({ "upstream": [], "downstream": [], "peers": [] }));
    if let Some(obj) = entry.as_object_mut() {
        let upstream = obj
            .entry("upstream".to_owned())
            .or_insert_with(|| Value::Array(Vec::new()));
        if let Some(list) = upstream.as_array_mut() {
            list.push(role_sub_target_json(
                feedback_role,
                feedback_eval,
                pin_instance,
                Some(placement),
            ));
        }
    }
}

/// Build the explicit per-role `{ upstream, downstream, peers }` subscription
/// topology for a linear `producer -> downstream` chain selected by Entry.
/// Derived `RouteDispatchPolicy` implementations can freely override this map
/// (e.g. adding multi-hop chains, peers, or fanout targets).
pub fn build_chain_role_subscriptions(
    producer_role: &str,
    downstream_role: &str,
    producer_eval: Option<&RoleRouteEvaluation>,
    downstream_eval: Option<&RoleRouteEvaluation>,
    pin_evaluated: bool,
    transfer_downstream: bool,
) -> Map<String, Value> {
    let mut by_role = Map::new();
    if !downstream_role.is_empty() && downstream_role != producer_role {
        by_role.insert(
            producer_role.to_owned(),
            json!({
                "upstream": [],
                "downstream": [
                    role_sub_target_json(
                        downstream_role,
                        downstream_eval,
                        pin_evaluated && !transfer_downstream,
                        None,
                    )
                ],
                "peers": []
            }),
        );
        by_role.insert(
            downstream_role.to_owned(),
            json!({
                "upstream": [
                    role_sub_target_json(producer_role, producer_eval, pin_evaluated, None)
                ],
                "downstream": [],
                "peers": []
            }),
        );
    } else {
        by_role.insert(
            producer_role.to_owned(),
            json!({
                "upstream": [],
                "downstream": [],
                "peers": []
            }),
        );
    }
    by_role
}

impl RouteDispatchPolicy for PrimaryOnlyPolicy {
    fn name(&self) -> &'static str {
        "entry.primary_route"
    }

    fn dispatch<'a>(&'a self, ctx: RouteDispatchContext<'a>) -> RouteDispatchFuture<'a> {
        Box::pin(async move {
            let sec = effective_secondary_config(ctx.cfg, ctx.scheduling.as_deref());
            let primary_lb = ctx.cfg.primary_lb();
            let downstream_lb = ctx.cfg.downstream_lb();
            let need_downstream = !sec.transfer_downstream_route_to_selected
                && !ctx.cfg.decode_role.is_empty()
                && ctx.cfg.decode_role != ctx.cfg.short_prefill_role;
            let mut chain: Vec<(&str, &str, &LoadBalanceSpec)> =
                vec![(&ctx.cfg.short_prefill_role, &ctx.cfg.primary_interface, &primary_lb)];
            if need_downstream {
                chain.push((&ctx.cfg.decode_role, &ctx.cfg.downstream_interface, &downstream_lb));
            }
            let mut group_eval: Option<RoleGroupRouteEvaluation> = if let Some(reg) = ctx.discovery {
                Some(
                    reg.evaluate_role_group_route_with_affinity_async(
                        ctx.cfg.logical_global_parameter(),
                        &chain,
                        ctx.session_id,
                        Some(ctx.request_key),
                        ctx.total_tokens,
                        ctx.by_role,
                        ctx.affinity,
                        false,
                        false,
                    )
                    .await
                    .map_err(|e| Error::Runtime(e.to_string()))?,
                )
            } else {
                None
            };
            if let Some(reg) = ctx.discovery {
                let missing_primary = group_eval
                    .as_ref()
                    .and_then(|g| g.by_role(&ctx.cfg.short_prefill_role))
                    .is_none();
                let missing_downstream = need_downstream
                    && group_eval
                        .as_ref()
                        .and_then(|g| g.by_role(&ctx.cfg.decode_role))
                        .is_none();
                if missing_primary || missing_downstream {
                    group_eval = Some(
                        reg.evaluate_role_group_route_with_affinity_async(
                            ctx.cfg.logical_global_parameter(),
                            &chain,
                            ctx.session_id,
                            Some(ctx.request_key),
                            ctx.total_tokens,
                            ctx.by_role,
                            ctx.affinity,
                            true,
                            false,
                        )
                        .await
                        .map_err(|e| Error::Runtime(e.to_string()))?,
                    );
                }
            }
            let primary_eval = group_eval
                .as_ref()
                .and_then(|g| g.by_role(&ctx.cfg.short_prefill_role))
                .cloned();
            let downstream_eval = group_eval
                .as_ref()
                .and_then(|g| g.by_role(&ctx.cfg.decode_role))
                .cloned();
            if ctx.discovery.is_some() {
                if primary_eval.is_none() {
                    return Err(Error::Runtime(format!(
                        "no routable replica available for primary role '{}'",
                        ctx.cfg.short_prefill_role
                    )));
                }
                if need_downstream && downstream_eval.is_none() {
                    return Err(Error::Runtime(format!(
                        "no routable replica available for downstream role '{}'",
                        ctx.cfg.decode_role
                    )));
                }
            }
            let mut eval_committed = false;
            if sec.pin_evaluated_target {
                if let Some(group) = &group_eval {
                    group
                        .commit_async()
                        .await
                        .map_err(|e| Error::Runtime(e.to_string()))?;
                    eval_committed = true;
                }
            }
            let pinned_targets = build_pinned_targets(
                sec.pin_evaluated_target,
                sec.transfer_downstream_route_to_selected,
                primary_eval.as_ref(),
                downstream_eval.as_ref(),
                eval_committed,
            );
            let role_subscriptions = build_chain_role_subscriptions(
                &ctx.cfg.short_prefill_role,
                &ctx.cfg.decode_role,
                primary_eval.as_ref(),
                downstream_eval.as_ref(),
                sec.pin_evaluated_target,
                sec.transfer_downstream_route_to_selected,
            );
            let mut active_roles = vec![ctx.cfg.short_prefill_role.clone()];
            if !ctx.cfg.decode_role.is_empty() && !active_roles.contains(&ctx.cfg.decode_role) {
                active_roles.push(ctx.cfg.decode_role.clone());
            }
            Ok(RouteDispatchOutcome {
                branch: "short",
                reason: "primary_only_policy".into(),
                selected_producer_role: ctx.cfg.short_prefill_role.clone(),
                selected_eval: primary_eval.clone(),
                primary_eval,
                downstream_eval,
                secondary_dispatched: false,
                transfer_downstream_to_selected: sec.transfer_downstream_route_to_selected,
                pinned_targets,
                active_parameter_roles: active_roles,
                role_subscriptions,
            })
        })
    }
}

fn should_reject_busy_overflow(
    reason: &str,
    primary_eval: Option<&RoleRouteEvaluation>,
    secondary_eval: Option<&RoleRouteEvaluation>,
) -> bool {
    reason == "primary_busy_overflow"
        && match (primary_eval, secondary_eval) {
            (Some(primary), Some(secondary)) => {
                secondary.effective_self_busy_ratio() >= primary.effective_self_busy_ratio()
                    || secondary.busy_ratio >= primary.busy_ratio
            }
            _ => false,
        }
}

impl RouteDispatchPolicy for SecondaryDispatchPolicy {
    fn name(&self) -> &'static str {
        "entry.secondary_dispatch_route"
    }

    fn dispatch<'a>(&'a self, ctx: RouteDispatchContext<'a>) -> RouteDispatchFuture<'a> {
        let decider = self.decider.clone();
        let last_primary_refresh_ms = self.last_primary_refresh_ms.clone();
        let last_secondary_refresh_ms = self.last_secondary_refresh_ms.clone();
        Box::pin(async move {
            let sec = effective_secondary_config(ctx.cfg, ctx.scheduling.as_deref());
            let primary_lb = ctx.cfg.primary_lb();
            let secondary_lb = ctx.cfg.secondary_lb();
            let downstream_lb = ctx.cfg.downstream_lb();
            let need_primary_downstream = !sec.transfer_downstream_route_to_selected
                && !ctx.cfg.decode_role.is_empty()
                && ctx.cfg.decode_role != ctx.cfg.short_prefill_role;
            let mut primary_chain: Vec<(&str, &str, &LoadBalanceSpec)> =
                vec![(&ctx.cfg.short_prefill_role, &ctx.cfg.primary_interface, &primary_lb)];
            if need_primary_downstream {
                primary_chain.push((
                    &ctx.cfg.decode_role,
                    &ctx.cfg.downstream_interface,
                    &downstream_lb,
                ));
            }
            // Speculatively evaluate the primary chain with `save_decision = false` so no
            // session/load/cursor state is persisted before the final branch is chosen.
            let mut primary_group: Option<RoleGroupRouteEvaluation> = if let Some(reg) = ctx.discovery {
                Some(
                    reg.evaluate_role_group_route_with_affinity_async(
                        ctx.cfg.logical_global_parameter(),
                        &primary_chain,
                        ctx.session_id,
                        Some(ctx.request_key),
                        ctx.total_tokens,
                        ctx.by_role,
                        ctx.affinity,
                        false,
                        false,
                    )
                    .await
                    .map_err(|e| Error::Runtime(e.to_string()))?,
                )
            } else {
                None
            };
            let mut primary_eval = primary_group
                .as_ref()
                .and_then(|g| g.by_role(&ctx.cfg.short_prefill_role))
                .cloned();
            let mut primary_downstream_eval = primary_group
                .as_ref()
                .and_then(|g| g.by_role(&ctx.cfg.decode_role))
                .cloned();

            let primary_missing_and_required =
                primary_eval.is_none() && (!sec.enabled || ctx.cfg.long_prefill_role.is_none());
            if ctx.discovery.is_some()
                && primary_eval.is_none()
                && (primary_missing_and_required
                    || Self::try_claim_refresh_slot(&last_primary_refresh_ms, 500))
            {
                if let Some(reg) = ctx.discovery {
                    primary_group = Some(
                        reg.evaluate_role_group_route_with_affinity_async(
                            ctx.cfg.logical_global_parameter(),
                            &primary_chain,
                            ctx.session_id,
                            Some(ctx.request_key),
                            ctx.total_tokens,
                            ctx.by_role,
                            ctx.affinity,
                            true,
                            false,
                        )
                        .await
                        .map_err(|e| Error::Runtime(e.to_string()))?,
                    );
                    primary_eval = primary_group
                        .as_ref()
                        .and_then(|g| g.by_role(&ctx.cfg.short_prefill_role))
                        .cloned();
                    primary_downstream_eval = primary_group
                        .as_ref()
                        .and_then(|g| g.by_role(&ctx.cfg.decode_role))
                        .cloned();
                }
                if primary_eval.is_none() && (!sec.enabled || ctx.cfg.long_prefill_role.is_none()) {
                    return Err(Error::Runtime(format!(
                        "no routable replica available for primary role '{}'",
                        ctx.cfg.short_prefill_role
                    )));
                }
            }

            let (branch, mut reason) = if ctx.discovery.is_some() && primary_eval.is_none() {
                ("long", "primary_role_unavailable".into())
            } else {
                decider.decide(&BranchDecisionInput {
                    total_tokens: ctx.total_tokens,
                    by_role: ctx.by_role,
                    short_role: &ctx.cfg.short_prefill_role,
                    long_role: ctx.cfg.long_prefill_role.as_deref(),
                    primary_eval: primary_eval.as_ref(),
                    secondary_config: &sec,
                    legacy_branch_routing: ctx
                        .scheduling
                        .as_deref()
                        .and_then(|s| s.branch_routing.as_object()),
                })
            };

            if branch == "long" {
                if let Some(secondary_role) = ctx.cfg.long_prefill_role.as_deref() {
                    let need_secondary_downstream = !sec.transfer_downstream_route_to_selected
                        && !ctx.cfg.decode_role.is_empty()
                        && ctx.cfg.decode_role != secondary_role;
                    let mut secondary_chain: Vec<(&str, &str, &LoadBalanceSpec)> =
                        vec![(secondary_role, &ctx.cfg.secondary_interface, &secondary_lb)];
                    if need_secondary_downstream {
                        secondary_chain.push((
                            &ctx.cfg.decode_role,
                            &ctx.cfg.downstream_interface,
                            &downstream_lb,
                        ));
                    }
                    // No separate liveness check interface: if evaluating secondary returns
                    // `None`, the secondary role has no available IP and falls back to primary.
                    let mut secondary_group: Option<RoleGroupRouteEvaluation> =
                        if let Some(reg) = ctx.discovery {
                            Some(
                                reg.evaluate_role_group_route_with_affinity_async(
                                    ctx.cfg.logical_global_parameter(),
                                    &secondary_chain,
                                    ctx.session_id,
                                    Some(ctx.request_key),
                                    ctx.total_tokens,
                                    ctx.by_role,
                                    ctx.affinity,
                                    false,
                                    false,
                                )
                                .await
                                .map_err(|e| Error::Runtime(e.to_string()))?,
                            )
                        } else {
                            None
                        };
                    let mut secondary_eval = secondary_group
                        .as_ref()
                        .and_then(|g| g.by_role(secondary_role))
                        .cloned();
                    if let Some(reg) = ctx.discovery {
                        // Refresh from Redis when the chosen secondary role has no cached replica
                        // so newly converted or scaled-out replicas (0 -> 1) are discovered
                        // immediately instead of falling back until local TTL expiry.
                        if secondary_eval.is_none()
                            && (primary_eval.is_none()
                                || Self::try_claim_refresh_slot(&last_secondary_refresh_ms, 500))
                        {
                            secondary_group = Some(
                                reg.evaluate_role_group_route_with_affinity_async(
                                    ctx.cfg.logical_global_parameter(),
                                    &secondary_chain,
                                    ctx.session_id,
                                    Some(ctx.request_key),
                                    ctx.total_tokens,
                                    ctx.by_role,
                                    ctx.affinity,
                                    true,
                                    false,
                                )
                                .await
                                .map_err(|e| Error::Runtime(e.to_string()))?,
                            );
                            secondary_eval = secondary_group
                                .as_ref()
                                .and_then(|g| g.by_role(secondary_role))
                                .cloned();
                        }
                    }
                    let busy_rejected = primary_eval.is_some()
                        && should_reject_busy_overflow(
                            &reason,
                            primary_eval.as_ref(),
                            secondary_eval.as_ref(),
                        );
                    if busy_rejected {
                        // Abandon secondary_group without committing so secondary state stays clean.
                        drop(secondary_group);
                        reason = "primary_busy_overflow_secondary_busier".into();
                    } else if ctx.discovery.is_none() || secondary_eval.is_some() {
                        let mut secondary_downstream_eval = secondary_group
                            .as_ref()
                            .and_then(|g| g.by_role(&ctx.cfg.decode_role))
                            .cloned();
                        if let Some(reg) = ctx.discovery {
                            if need_secondary_downstream && secondary_downstream_eval.is_none() {
                                secondary_group = Some(
                                    reg.evaluate_role_group_route_with_affinity_async(
                                        ctx.cfg.logical_global_parameter(),
                                        &secondary_chain,
                                        ctx.session_id,
                                        Some(ctx.request_key),
                                        ctx.total_tokens,
                                        ctx.by_role,
                                        ctx.affinity,
                                        true,
                                        false,
                                    )
                                    .await
                                    .map_err(|e| Error::Runtime(e.to_string()))?,
                                );
                                secondary_eval = secondary_group
                                    .as_ref()
                                    .and_then(|g| g.by_role(secondary_role))
                                    .cloned();
                                secondary_downstream_eval = secondary_group
                                    .as_ref()
                                    .and_then(|g| g.by_role(&ctx.cfg.decode_role))
                                    .cloned();
                                if secondary_eval.is_some() && secondary_downstream_eval.is_none() {
                                    return Err(Error::Runtime(format!(
                                        "no routable replica available for downstream role '{}'",
                                        ctx.cfg.decode_role
                                    )));
                                }
                            }
                        }
                        if ctx.discovery.is_none() || secondary_eval.is_some() {
                            // Drop primary_group so its downstream evaluation is never committed.
                            drop(primary_group);
                            let mut eval_committed = false;
                            if sec.pin_evaluated_target {
                                if let Some(group) = &secondary_group {
                                    group
                                        .commit_async()
                                        .await
                                        .map_err(|e| Error::Runtime(e.to_string()))?;
                                    eval_committed = true;
                                }
                            }
                            let feedback_to_primary =
                                ctx.cfg.effective_secondary_feedback_to_primary()
                                    && !ctx.cfg.short_prefill_role.is_empty()
                                    && ctx.cfg.short_prefill_role != secondary_role;
                            if feedback_to_primary {
                                if let Some(pe) = primary_eval.as_ref() {
                                    pe.commit_strategy_only_async()
                                        .await
                                        .map_err(|e| Error::Runtime(e.to_string()))?;
                                }
                            }
                            let pinned_targets = build_pinned_targets(
                                sec.pin_evaluated_target,
                                sec.transfer_downstream_route_to_selected,
                                secondary_eval.as_ref(),
                                secondary_downstream_eval.as_ref(),
                                eval_committed,
                            );
                            let mut role_subscriptions = build_chain_role_subscriptions(
                                secondary_role,
                                &ctx.cfg.decode_role,
                                secondary_eval.as_ref(),
                                secondary_downstream_eval.as_ref(),
                                sec.pin_evaluated_target,
                                sec.transfer_downstream_route_to_selected,
                            );
                            if feedback_to_primary {
                                if primary_eval.is_some() {
                                    append_upstream_feedback_target(
                                        &mut role_subscriptions,
                                        secondary_role,
                                        &ctx.cfg.short_prefill_role,
                                        primary_eval.as_ref(),
                                        true,
                                        "below_l1",
                                    );
                                } else if ctx.discovery.is_none() {
                                    append_upstream_feedback_target(
                                        &mut role_subscriptions,
                                        secondary_role,
                                        &ctx.cfg.short_prefill_role,
                                        None,
                                        false,
                                        "below_l1",
                                    );
                                }
                            }
                            let mut active_roles = vec![secondary_role.to_owned()];
                            if !ctx.cfg.decode_role.is_empty()
                                && !active_roles.contains(&ctx.cfg.decode_role)
                            {
                                active_roles.push(ctx.cfg.decode_role.clone());
                            }
                            return Ok(RouteDispatchOutcome {
                                branch: "long",
                                reason,
                                selected_producer_role: secondary_role.to_owned(),
                                primary_eval,
                                selected_eval: secondary_eval,
                                downstream_eval: secondary_downstream_eval,
                                secondary_dispatched: true,
                                transfer_downstream_to_selected: sec
                                    .transfer_downstream_route_to_selected,
                                pinned_targets,
                                active_parameter_roles: active_roles,
                                role_subscriptions,
                            });
                        } else {
                            reason = format!("{reason}_fallback_secondary_unavailable");
                        }
                    } else {
                        // Secondary has no available IP -> fall back to primary; fail immediately
                        // below if primary is also unavailable.
                        if primary_eval.is_none() {
                            return Err(Error::Runtime(format!(
                                "no routable replica available for secondary role '{}' or fallback primary role '{}'",
                                secondary_role, ctx.cfg.short_prefill_role
                            )));
                        }
                        reason = format!("{reason}_fallback_secondary_unavailable");
                    }
                }
            }

            if let Some(reg) = ctx.discovery {
                if primary_eval.is_none()
                    || (need_primary_downstream && primary_downstream_eval.is_none())
                {
                    primary_group = Some(
                        reg.evaluate_role_group_route_with_affinity_async(
                            ctx.cfg.logical_global_parameter(),
                            &primary_chain,
                            ctx.session_id,
                            Some(ctx.request_key),
                            ctx.total_tokens,
                            ctx.by_role,
                            ctx.affinity,
                            true,
                            false,
                        )
                        .await
                        .map_err(|e| Error::Runtime(e.to_string()))?,
                    );
                    primary_eval = primary_group
                        .as_ref()
                        .and_then(|g| g.by_role(&ctx.cfg.short_prefill_role))
                        .cloned();
                    primary_downstream_eval = primary_group
                        .as_ref()
                        .and_then(|g| g.by_role(&ctx.cfg.decode_role))
                        .cloned();
                }
                if primary_eval.is_none() {
                    return Err(Error::Runtime(format!(
                        "no routable replica available for primary role '{}'",
                        ctx.cfg.short_prefill_role
                    )));
                }
                if need_primary_downstream && primary_downstream_eval.is_none() {
                    return Err(Error::Runtime(format!(
                        "no routable replica available for downstream role '{}'",
                        ctx.cfg.decode_role
                    )));
                }
            }

            let mut eval_committed = false;
            if sec.pin_evaluated_target {
                if let Some(group) = &primary_group {
                    group
                        .commit_async()
                        .await
                        .map_err(|e| Error::Runtime(e.to_string()))?;
                    eval_committed = true;
                }
            }
            let pinned_targets = build_pinned_targets(
                sec.pin_evaluated_target,
                sec.transfer_downstream_route_to_selected,
                primary_eval.as_ref(),
                primary_downstream_eval.as_ref(),
                eval_committed,
            );
            let role_subscriptions = build_chain_role_subscriptions(
                &ctx.cfg.short_prefill_role,
                &ctx.cfg.decode_role,
                primary_eval.as_ref(),
                primary_downstream_eval.as_ref(),
                sec.pin_evaluated_target,
                sec.transfer_downstream_route_to_selected,
            );
            let mut active_roles = vec![ctx.cfg.short_prefill_role.clone()];
            if !ctx.cfg.decode_role.is_empty() && !active_roles.contains(&ctx.cfg.decode_role) {
                active_roles.push(ctx.cfg.decode_role.clone());
            }
            Ok(RouteDispatchOutcome {
                branch: "short",
                reason,
                selected_producer_role: ctx.cfg.short_prefill_role.clone(),
                selected_eval: primary_eval.clone(),
                primary_eval,
                downstream_eval: primary_downstream_eval,
                secondary_dispatched: false,
                transfer_downstream_to_selected: sec.transfer_downstream_route_to_selected,
                pinned_targets,
                active_parameter_roles: active_roles,
                role_subscriptions,
            })
        })
    }
}

pub struct CacheRouteForward {
    config: CacheRouteConfig,
    discovery: Option<ServiceRegistry>,
    output: Option<OutputBridge>,
    media: Option<omni_flow_data_flow_v2::sdk::blob::read_service::BlobReader>,
    policy: Arc<dyn RouteDispatchPolicy>,
}

pub fn resolve_default_route_policy(config: &CacheRouteConfig) -> Arc<dyn RouteDispatchPolicy> {
    match config.route_policy_implementation.as_deref() {
        Some("entry.primary_route") => Arc::new(PrimaryOnlyPolicy),
        _ => Arc::new(SecondaryDispatchPolicy::default()),
    }
}

impl CacheRouteForward {
    pub fn new(
        config: CacheRouteConfig,
        discovery: Option<ServiceRegistry>,
        output: Option<OutputBridge>,
    ) -> Result<Self> {
        let policy = resolve_default_route_policy(&config);
        Self::with_policy(config, discovery, output, policy)
    }

    pub fn with_policy(
        config: CacheRouteConfig,
        discovery: Option<ServiceRegistry>,
        output: Option<OutputBridge>,
        policy: Arc<dyn RouteDispatchPolicy>,
    ) -> Result<Self> {
        if let Some(out) = &output {
            out.require_native_framework("Entry cache_route output", false)
                .map_err(invalid)?;
        }
        Ok(Self {
            config,
            discovery,
            output,
            media: None,
            policy,
        })
    }

    pub fn with_media(
        mut self,
        media: Option<omni_flow_data_flow_v2::sdk::blob::read_service::BlobReader>,
    ) -> Self {
        self.media = media;
        self
    }
}

const TRANSPORT_ADAPTER_TAG: &str = omni_native_runtime::limits::TRANSPORT_ADAPTER_TAG;

fn unwrap_transport_adapter(mut value: &Value) -> &Value {
    while let Some(obj) = value.as_object() {
        if matches!(
            obj.get(TRANSPORT_ADAPTER_TAG).and_then(Value::as_str),
            Some("omni.tensor-meta/v1" | "omni.allocation-info/v1")
        ) {
            if let Some(inner) = obj.get("value") {
                value = inner;
                continue;
            }
        }
        break;
    }
    value
}

fn unwrap_alloc_ref(mut value: &Value) -> &Value {
    loop {
        let next = unwrap_transport_adapter(value);
        if let Some(obj) = next.as_object() {
            if obj.get("source").is_some_and(Value::is_null) {
                if let Some(inner) = obj.get("value") {
                    value = inner;
                    continue;
                }
            }
        }
        return next;
    }
}

fn unwrap_scalar_ref(mut value: &Value) -> &Value {
    loop {
        value = unwrap_alloc_ref(value);
        if let Some(arr) = value.as_array() {
            if arr.len() == 1 {
                value = &arr[0];
                continue;
            }
        }
        return value;
    }
}

fn unwrap_list(value: &Value) -> Vec<&Value> {
    let mut out = Vec::new();
    fn collect<'a>(v: &'a Value, out: &mut Vec<&'a Value>) {
        let v = unwrap_alloc_ref(v);
        match v {
            Value::Null => {}
            Value::Array(items) => {
                for item in items {
                    collect(item, out);
                }
            }
            other => out.push(other),
        }
    }
    collect(value, &mut out);
    out
}

fn value_to_i64(value: &Value) -> Option<i64> {
    let v = unwrap_scalar_ref(value);
    match v {
        Value::Number(n) => n.as_i64().or_else(|| n.as_u64().map(|u| u as i64)),
        Value::Bool(b) => Some(i64::from(*b)),
        Value::String(s) => {
            let t = s.trim();
            if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                i64::from_str_radix(hex, 16).ok()
            } else {
                t.parse::<i64>().ok()
            }
        }
        _ => None,
    }
}

fn normalize_hash_i128(value: &Value) -> Result<i128> {
    let v = unwrap_scalar_ref(value);
    match v {
        Value::Bool(b) => Ok(i128::from(*b)),
        Value::Number(n) => n
            .as_i64()
            .map(i128::from)
            .or_else(|| n.as_u64().map(i128::from))
            .ok_or_else(|| invalid("non-integer modality hash_id")),
        Value::String(s) => {
            let text = s.trim();
            if let Some(hex) = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
                if let Ok(parsed) = i128::from_str_radix(hex, 16) {
                    return Ok(parsed);
                }
            } else if let Ok(parsed) = text.parse::<i128>() {
                return Ok(parsed);
            }
            let mut hasher = Blake2bVar::new(8).map_err(|e| invalid(e.to_string()))?;
            hasher.update(text.as_bytes());
            let mut out = [0u8; 8];
            hasher.finalize_variable(&mut out).map_err(|e| invalid(e.to_string()))?;
            Ok(i128::from(u64::from_le_bytes(out) & 0x7FFF_FFFF))
        }
        _ => Err(invalid("unsupported modality hash_id type")),
    }
}

fn extract_int_vec(value: &Value) -> Result<Vec<i128>> {
    let unwrapped = unwrap_scalar_ref(value);
    let items = unwrapped
        .as_array()
        .ok_or_else(|| invalid("entry.cache_route requires full_text_ids integer sequence"))?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let n = value_to_i64(item)
            .ok_or_else(|| invalid("entry.cache_route full_text_ids must contain integers"))?;
        out.push(i128::from(n));
    }
    Ok(out)
}

#[cfg(test)]
fn build_sequence_hash_ids(
    tokens: &[i128],
    pad_token_id: Option<i128>,
    modality_hashes: &[i128],
    modality_lens: &[usize],
) -> Result<Vec<i128>> {
    build_sequence_hash_ids_with_spans(tokens, pad_token_id, modality_hashes, modality_lens, None)
}

fn build_sequence_hash_ids_with_spans(
    tokens: &[i128],
    pad_token_id: Option<i128>,
    modality_hashes: &[i128],
    modality_lens: &[usize],
    modality_spans: Option<&[(usize, usize)]>,
) -> Result<Vec<i128>> {
    if modality_hashes.is_empty() {
        return Ok(tokens.to_vec());
    }
    if modality_hashes.len() != modality_lens.len() {
        return Err(invalid("modality_hash_ids and modality_token_lens length mismatch"));
    }
    let runs: Vec<(usize, usize)> = if let Some(spans) = modality_spans.filter(|s| s.len() == modality_hashes.len()) {
        let mut parsed = Vec::with_capacity(spans.len());
        let mut cursor = 0usize;
        for &(offset, length) in spans {
            let Some(end) = offset.checked_add(length) else {
                return Err(invalid("modality span offset + length overflow"));
            };
            if offset < cursor || length == 0 || end > tokens.len() {
                return Err(invalid(format!(
                    "invalid modality span ({offset}, {length}) for token sequence length {} (cursor={cursor})",
                    tokens.len()
                )));
            }
            parsed.push((offset, end));
            cursor = end;
        }
        parsed
    } else {
        Vec::new()
    };
    let runs = if !runs.is_empty() {
        runs
    } else {
        let pad = pad_token_id.ok_or_else(|| invalid("pad_token_id is required when modality items are present"))?;
        let mut scanned = Vec::new();
        let mut idx = 0usize;
        while idx < tokens.len() {
            if tokens[idx] == pad {
                let start = idx;
                while idx < tokens.len() && tokens[idx] == pad {
                    idx += 1;
                }
                scanned.push((start, idx));
            } else {
                idx += 1;
            }
        }
        if scanned.len() != modality_hashes.len() {
            return Err(invalid(format!(
                "pad_token_id runs ({}) do not match modality count ({})",
                scanned.len(),
                modality_hashes.len()
            )));
        }
        scanned
    };
    let extra: usize = modality_lens.iter().sum();
    let mut expanded = Vec::with_capacity(tokens.len() + extra);
    let mut cursor = 0usize;
    for (((start, end), &hash_val), &target_len) in runs
        .iter()
        .zip(modality_hashes.iter())
        .zip(modality_lens.iter())
    {
        expanded.extend_from_slice(&tokens[cursor..*start]);
        let base = hash_val as u64;
        for pos in 0..target_len {
            let mixed = (base ^ ((pos as u64).wrapping_mul(2_654_435_761))) & 0x7FFF_FFFF;
            expanded.push(i128::from(mixed));
        }
        cursor = *end;
    }
    expanded.extend_from_slice(&tokens[cursor..]);
    Ok(expanded)
}

fn matches_branch_rule(
    rule: &Map<String, Value>,
    total_tokens: usize,
    short_matched: usize,
    short_uncached: usize,
    short_hit_ratio: f64,
    primary_busy_ratio: f64,
    long_matched: usize,
    long_uncached: usize,
    long_hit_ratio: f64,
) -> bool {
    let Some(when) = rule.get("when").and_then(Value::as_object) else {
        return true;
    };
    let metric_of = |name: &str| -> Option<f64> {
        match name {
            "total_tokens" => Some(total_tokens as f64),
            "short_matched_tokens" | "primary_matched_tokens" => Some(short_matched as f64),
            "short_uncached_tokens" | "primary_uncached_tokens" => Some(short_uncached as f64),
            "short_hit_ratio" | "primary_hit_ratio" => Some(short_hit_ratio),
            "primary_busy_ratio" => Some(primary_busy_ratio),
            "long_matched_tokens" | "secondary_matched_tokens" => Some(long_matched as f64),
            "long_uncached_tokens" | "secondary_uncached_tokens" => Some(long_uncached as f64),
            "long_hit_ratio" | "secondary_hit_ratio" => Some(long_hit_ratio),
            _ => None,
        }
    };
    for (key, cond) in when {
        match key.as_str() {
            "min_total_tokens" if cond.as_u64().is_some_and(|n| (total_tokens as u64) < n) => return false,
            "max_total_tokens" if cond.as_u64().is_some_and(|n| (total_tokens as u64) > n) => return false,
            "min_uncached_tokens" | "min_primary_uncached_tokens"
                if cond.as_u64().is_some_and(|n| (short_uncached as u64) < n) => return false,
            "max_uncached_tokens" | "max_primary_uncached_tokens"
                if cond.as_u64().is_some_and(|n| (short_uncached as u64) > n) => return false,
            "min_short_hit_ratio" | "min_primary_hit_ratio"
                if cond.as_f64().is_some_and(|v| short_hit_ratio < v) => return false,
            "max_short_hit_ratio" | "max_primary_hit_ratio"
                if cond.as_f64().is_some_and(|v| short_hit_ratio > v) => return false,
            "min_primary_busy_ratio" if cond.as_f64().is_some_and(|v| primary_busy_ratio < v) => return false,
            "max_primary_busy_ratio" if cond.as_f64().is_some_and(|v| primary_busy_ratio > v) => return false,
            "min_long_hit_ratio" | "min_secondary_hit_ratio"
                if cond.as_f64().is_some_and(|v| long_hit_ratio < v) => return false,
            "long_matched_gt_short" if cond.as_bool().is_some_and(|b| b != (long_matched > short_matched)) => return false,
            other => {
                if let (Some(val), Some(obj)) = (metric_of(other), cond.as_object()) {
                    if obj.get("gt").and_then(Value::as_f64).is_some_and(|v| !(val > v)) { return false; }
                    if obj.get("gte").and_then(Value::as_f64).is_some_and(|v| !(val >= v)) { return false; }
                    if obj.get("lt").and_then(Value::as_f64).is_some_and(|v| !(val < v)) { return false; }
                    if obj.get("lte").and_then(Value::as_f64).is_some_and(|v| !(val <= v)) { return false; }
                }
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub fn decide_secondary_dispatch(
    total_tokens: usize,
    by_role: &BTreeMap<String, Vec<RoleAffinityHit>>,
    short_role: &str,
    long_role: Option<&str>,
    primary_eval: Option<&RoleRouteEvaluation>,
    sec: &SecondaryDispatchConfig,
    legacy_branch_routing: Option<&Map<String, Value>>,
) -> (&'static str, String) {
    if !sec.enabled || long_role.is_none() {
        return (
            "short",
            if !sec.enabled {
                "secondary_dispatch_disabled".into()
            } else {
                "secondary_role_unconfigured".into()
            },
        );
    }

    let best_short = by_role.get(short_role).and_then(|v| v.first());
    let best_long = long_role.and_then(|r| by_role.get(r)).and_then(|v| v.first());

    let (short_matched, short_uncached, short_hit_ratio, primary_busy_ratio) =
        if let Some(ev) = primary_eval {
            (
                ev.matched_tokens,
                ev.uncached_tokens,
                ev.hit_ratio,
                ev.effective_self_busy_ratio(),
            )
        } else {
            let matched = best_short.map_or(0, |h| h.matched_tokens);
            let uncached = total_tokens.saturating_sub(matched);
            let ratio = if total_tokens > 0 {
                (matched as f64) / (total_tokens as f64)
            } else {
                0.0
            };
            (matched, uncached, ratio, 0.0)
        };
    let long_matched = best_long.map_or(0, |h| h.matched_tokens);
    let long_uncached = total_tokens.saturating_sub(long_matched);
    let long_hit_ratio = if total_tokens > 0 {
        (long_matched as f64) / (total_tokens as f64)
    } else {
        0.0
    };

    let rules_holder: Option<(Option<&str>, &Vec<Value>)> = match &sec.rules {
        Value::Array(arr) if !arr.is_empty() => Some((Some("short"), arr)),
        Value::Object(obj) => obj
            .get("rules")
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty())
            .map(|a| (obj.get("default_branch").and_then(Value::as_str), a)),
        _ => legacy_branch_routing.and_then(|br| {
            br.get("rules")
                .and_then(Value::as_array)
                .filter(|a| !a.is_empty())
                .map(|a| (br.get("default_branch").and_then(Value::as_str), a))
        }),
    };
    if let Some((default_branch_opt, rules)) = rules_holder {
        let default_branch = match default_branch_opt {
            Some("long" | "secondary") => "long",
            _ => "short",
        };
        for (idx, item) in rules.iter().enumerate() {
            let Some(rule) = item.as_object() else {
                continue;
            };
            let target = match rule.get("branch").and_then(Value::as_str) {
                Some("long" | "secondary") => "long",
                Some("short" | "primary") => "short",
                _ => continue,
            };
            if matches_branch_rule(
                rule,
                total_tokens,
                short_matched,
                short_uncached,
                short_hit_ratio,
                primary_busy_ratio,
                long_matched,
                long_uncached,
                long_hit_ratio,
            ) {
                let reason = rule
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("json_rule_{idx}"));
                return (target, reason);
            }
        }
        return (default_branch, "json_default_branch".into());
    }

    let warm_uncached_cap = sec.effective_warm_max_primary_uncached_tokens();
    let is_warm_short = short_matched > 0
        && short_hit_ratio >= sec.min_primary_hit_ratio
        && short_uncached <= warm_uncached_cap;
    let is_within_short_uncached = short_uncached <= sec.max_primary_uncached_tokens;
    let primary_prefers_short = is_warm_short || is_within_short_uncached;
    if !primary_prefers_short {
        if best_long.is_some() && long_matched > short_matched {
            ("long", "secondary_cache_hit".into())
        } else if short_uncached > sec.max_primary_uncached_tokens {
            ("long", "secondary_uncached_overflow".into())
        } else {
            ("short", "default_primary".into())
        }
    } else if primary_busy_ratio > sec.max_primary_busy_ratio {
        ("long", "primary_busy_overflow".into())
    } else if is_warm_short || (short_matched > 0 && is_within_short_uncached) {
        ("short", "warm_primary_cache_hit".into())
    } else if is_within_short_uncached {
        ("short", "within_primary_uncached_threshold".into())
    } else {
        ("short", "default_primary".into())
    }
}

#[cfg(test)]
fn decide_branch(
    total_tokens: usize,
    by_role: &BTreeMap<String, Vec<RoleAffinityHit>>,
    short_role: &str,
    long_role: Option<&str>,
    short_max_uncached: usize,
    warm_hit_ratio: f64,
    branch_routing: Option<&Map<String, Value>>,
) -> (&'static str, String) {
    let sec = SecondaryDispatchConfig {
        enabled: true,
        max_primary_uncached_tokens: short_max_uncached,
        min_primary_hit_ratio: warm_hit_ratio,
        ..SecondaryDispatchConfig::default()
    };
    decide_secondary_dispatch(
        total_tokens,
        by_role,
        short_role,
        long_role,
        None,
        &sec,
        branch_routing,
    )
}

fn flatten_forward_value(value: Value) -> Value {
    if let Value::Array(mut arr) = value {
        if arr.len() == 1 && arr[0].is_array() {
            return arr.pop().unwrap();
        }
        return Value::Array(arr);
    }
    value
}

fn has_physical_source(value: &Value) -> bool {
    match unwrap_transport_adapter(value) {
        Value::Object(obj) => obj.get("source").is_some_and(|s| !s.is_null()),
        Value::Array(items) => items.iter().any(has_physical_source),
        _ => false,
    }
}

async fn materialize_int_field(
    field_name: &str,
    raw: &Value,
    output: Option<&OutputBridge>,
    request_key: &omni_flow_control::protocol::RequestKey,
) -> Result<Vec<i128>> {
    if !has_physical_source(raw) {
        return extract_int_vec(raw);
    }
    let mut single = Map::new();
    single.insert(field_name.into(), flatten_forward_value(raw.clone()));
    if let Some(out) = output {
        let materialized = out
            .for_request(request_key.gc_id(), Some(request_key.session_id()))
            .materialize_binary(single, Some(field_name))
            .await
            .map_err(invalid)?;
        if let Some(tensors) = materialized.binary {
            let mut values = Vec::new();
            for tensor in tensors {
                values.extend(
                    output::tensor_integers(&tensor.spec, &tensor.bytes).map_err(invalid)?,
                );
            }
            Ok(values)
        } else {
            let val = materialized
                .fields
                .get(field_name)
                .ok_or_else(|| invalid(format!("materialized {field_name} missing")))?;
            extract_int_vec(val)
        }
    } else {
        let plan = output::plan(single, "cpu").map_err(invalid)?;
        if !plan.reads.is_empty() {
            return Err(invalid(format!(
                "native entry.cache_route requires MM output service for physical {field_name}"
            )));
        }
        let finished = output::finish(plan.fields);
        let val = finished
            .get(field_name)
            .ok_or_else(|| invalid(format!("materialized {field_name} missing")))?;
        extract_int_vec(val)
    }
}

impl Forward for CacheRouteForward {
    fn execution_contract(&self) -> ExecutionContract {
        match &self.output {
            Some(out) => ExecutionContract::NATIVE.union(out.execution_contract()),
            None => ExecutionContract::NATIVE,
        }
    }

    fn start(
        &self,
        input: ActivationPayload,
        invocation: &ForwardInvocation,
        _emit_sync: &mut (dyn FnMut(Fields) -> Result<()> + Send),
        emit: AsyncEmit,
    ) -> Result<ForwardFuture> {
        let cfg = self.config.clone();
        let discovery = self.discovery.clone();
        let output = self.output.clone();
        let media = self.media.clone();
        let policy = self.policy.clone();
        let request_key = invocation.request.clone();
        let user_meta = invocation.user_meta.clone();
        let cancel = invocation.cancellation.clone();
        Ok(Box::pin(async move {
            if cancel.is_cancelled() {
                return Err(Error::Settled);
            }
            let params = input.into_flat();
            let sys_prompt_hash = user_meta
                .get(omni_flow_control::protocol::events::SYSTEM_PROMPT_HASH)
                .or_else(|| params.get(omni_flow_control::protocol::events::SYSTEM_PROMPT_HASH))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let raw_full_text_ids = params
                .get("full_text_ids")
                .ok_or_else(|| invalid("entry.cache_route requires full_text_ids"))?;

            let raw_tokens = materialize_int_field(
                "full_text_ids",
                raw_full_text_ids,
                output.as_ref(),
                &request_key,
            )
            .await?;
            if cancel.is_cancelled() {
                return Err(Error::Settled);
            }

            let pad_token_id = params
                .get("pad_token_id")
                .and_then(|v| unwrap_list(v).into_iter().next())
                .and_then(value_to_i64)
                .map(i128::from);
            let modality_count = params
                .get("modality_count")
                .and_then(value_to_i64)
                .unwrap_or(0)
                .max(0) as usize;

            let mut hashes = Vec::new();
            let mut lens = Vec::new();
            let mut spans: Option<Vec<(usize, usize)>> = None;
            let mut local_computed_hashes: Option<Vec<Value>> = None;
            let mut local_computed_lens: Option<Vec<Value>> = None;
            if modality_count > 0 {
                let raw_hashes = params
                    .get("modality_hash_id")
                    .or_else(|| params.get("hash_id"));
                let raw_lens = params.get("modality_token_len");
                let force_local = cfg.modality_meta_mode.eq_ignore_ascii_case("local_rust");
                let allow_local = !cfg.modality_meta_mode.eq_ignore_ascii_case("encoder_inspect");
                if !force_local && raw_hashes.is_some() && raw_lens.is_some() {
                    let (rh, rl) = (raw_hashes.unwrap(), raw_lens.unwrap());
                    if has_physical_source(rh) {
                        let hash_key = if params.contains_key("modality_hash_id") {
                            "modality_hash_id"
                        } else {
                            "hash_id"
                        };
                        hashes.extend(
                            materialize_int_field(hash_key, rh, output.as_ref(), &request_key)
                                .await?,
                        );
                    } else {
                        for item in unwrap_list(rh) {
                            hashes.push(normalize_hash_i128(item)?);
                        }
                    }
                    if has_physical_source(rl) {
                        for n in materialize_int_field(
                            "modality_token_len",
                            rl,
                            output.as_ref(),
                            &request_key,
                        )
                        .await?
                        {
                            lens.push(n.max(0) as usize);
                        }
                    } else {
                        for item in unwrap_list(rl) {
                            let n = value_to_i64(item).unwrap_or(0).max(0) as usize;
                            lens.push(n);
                        }
                    }
                    if hashes.len() != modality_count || lens.len() != modality_count {
                        return Err(invalid(format!(
                            "entry.cache_route modality_count ({modality_count}) does not match hashes ({}) / lens ({})",
                            hashes.len(),
                            lens.len()
                        )));
                    }
                    let mut sorted_offsets: Vec<i64> = params
                        .get("modality_offset")
                        .map(|ro| unwrap_list(ro).into_iter().filter_map(value_to_i64).collect())
                        .unwrap_or_default();
                    let mut source_lengths: Vec<i64> = params
                        .get("modality_source_length")
                        .map(|rs| unwrap_list(rs).into_iter().filter_map(value_to_i64).collect())
                        .unwrap_or_default();
                    if sorted_offsets.len() == hashes.len()
                        && sorted_offsets.len() == lens.len()
                        && sorted_offsets.len() > 1
                    {
                        let mut order: Vec<usize> = (0..sorted_offsets.len()).collect();
                        order.sort_by_key(|&i| sorted_offsets[i]);
                        hashes = order.iter().map(|&i| hashes[i]).collect();
                        lens = order.iter().map(|&i| lens[i]).collect();
                        sorted_offsets = order.iter().map(|&i| sorted_offsets[i]).collect();
                        if source_lengths.len() == order.len() {
                            source_lengths = order.iter().map(|&i| source_lengths[i]).collect();
                        }
                    }
                    if sorted_offsets.len() == hashes.len()
                        && source_lengths.len() == hashes.len()
                        && sorted_offsets.iter().all(|&v| v >= 0)
                        && source_lengths.iter().all(|&v| v > 0)
                    {
                        spans = Some(
                            sorted_offsets
                                .into_iter()
                                .zip(source_lengths)
                                .map(|(off, len)| (off as usize, len as usize))
                                .collect(),
                        );
                    }
                } else if allow_local && cfg.media_layout.is_some() {
                    let spec = cfg.media_layout.as_ref().unwrap();
                    let raw_images = params
                        .get("image")
                        .map(unwrap_list)
                        .unwrap_or_default();
                    let raw_urls = params
                        .get("image_url")
                        .map(unwrap_list)
                        .unwrap_or_default();
                    let raw_explicit_hashes = params
                        .get("hash_id")
                        .or_else(|| params.get("modality_hash_id"))
                        .map(unwrap_list)
                        .unwrap_or_default();
                    let req_ctx = crate::RequestContext {
                        session_id: request_key.session_id().to_owned(),
                        request_id: request_key.gc_id().to_owned(),
                    };
                    let mut item_hashes_json: Vec<Value> = Vec::with_capacity(modality_count);
                    let mut item_lens_json: Vec<Value> = Vec::with_capacity(modality_count);
                    let mut item_sources: Vec<(String, Option<&str>)> =
                        Vec::with_capacity(modality_count);
                    for item_idx in 0..modality_count {
                        let payload_val = raw_images
                            .get(item_idx)
                            .copied()
                            .or_else(|| raw_urls.get(item_idx).copied())
                            .ok_or_else(|| {
                                invalid(format!(
                                    "entry.cache_route local_rust mode missing image/image_url for item {item_idx}"
                                ))
                            })?;
                        let source_str = payload_val
                            .as_str()
                            .or_else(|| payload_val.get("url").and_then(Value::as_str))
                            .or_else(|| raw_urls.get(item_idx).and_then(|v| v.as_str()))
                            .ok_or_else(|| {
                                invalid(format!(
                                    "entry.cache_route local_rust mode requires URI/path/data-URI string for item {item_idx}"
                                ))
                            })?;
                        let item_url = raw_urls.get(item_idx).and_then(|v| v.as_str());
                        item_sources.push((source_str.to_owned(), item_url));
                    }
                    let item_dims: Vec<Option<(u32, u32)>> = if spec.needs_image_dimensions() {
                        let apply_exif = spec.apply_exif_orientation();
                        if modality_count == 1 {
                            vec![
                                crate::media::image_size_with_exif(
                                    item_sources[0].0.clone(),
                                    media.as_ref(),
                                    &req_ctx,
                                    apply_exif,
                                )
                                .await
                                .map_err(invalid)?,
                            ]
                        } else {
                            let futs = item_sources.iter().map(|(src, _)| {
                                crate::media::image_size_with_exif(
                                    src.clone(),
                                    media.as_ref(),
                                    &req_ctx,
                                    apply_exif,
                                )
                            });
                            futures_util::future::try_join_all(futs)
                                .await
                                .map_err(invalid)?
                        }
                    } else {
                        vec![None; modality_count]
                    };
                    for (item_idx, ((source_str, item_url), dims_opt)) in
                        item_sources.iter().zip(item_dims.into_iter()).enumerate()
                    {
                        let token_len = if spec.needs_image_dimensions() {
                            let dims = dims_opt.ok_or_else(|| {
                                invalid(format!(
                                    "entry.cache_route local_rust mode could not parse image header dimensions for '{source_str}'; use encoder_inspect mode for remote/dynamic media"
                                ))
                            })?;
                            spec.compute_token_len(dims.0, dims.1).map_err(invalid)?
                        } else {
                            spec.compute_token_len(1, 1).map_err(invalid)?
                        };
                        let hash_i128 = if let Some(explicit) = raw_explicit_hashes
                            .get(item_idx)
                            .copied()
                            .filter(|v| !v.is_null())
                        {
                            normalize_hash_i128(explicit)?
                        } else {
                            let seed = omni_flow_compute_entry::media_layout::canonical_modality_seed(
                                *item_url,
                                source_str,
                            );
                            i128::from(
                                omni_flow_compute_entry::media_layout::compute_modality_hash_id(
                                    &seed,
                                    spec.processor_signature(),
                                ),
                            )
                        };
                        hashes.push(hash_i128);
                        lens.push(token_len);
                        item_hashes_json.push(json!(hash_i128 as i64));
                        item_lens_json.push(json!(token_len as i64));
                    }
                    local_computed_hashes = Some(item_hashes_json);
                    local_computed_lens = Some(item_lens_json);
                    let mut sorted_offsets: Vec<i64> = params
                        .get("modality_offset")
                        .map(|ro| unwrap_list(ro).into_iter().filter_map(value_to_i64).collect())
                        .unwrap_or_default();
                    let mut source_lengths: Vec<i64> = params
                        .get("modality_source_length")
                        .map(|rs| unwrap_list(rs).into_iter().filter_map(value_to_i64).collect())
                        .unwrap_or_default();
                    if sorted_offsets.len() == hashes.len()
                        && sorted_offsets.len() == lens.len()
                        && sorted_offsets.len() > 1
                    {
                        let mut order: Vec<usize> = (0..sorted_offsets.len()).collect();
                        order.sort_by_key(|&i| sorted_offsets[i]);
                        hashes = order.iter().map(|&i| hashes[i]).collect();
                        lens = order.iter().map(|&i| lens[i]).collect();
                        sorted_offsets = order.iter().map(|&i| sorted_offsets[i]).collect();
                        if source_lengths.len() == order.len() {
                            source_lengths = order.iter().map(|&i| source_lengths[i]).collect();
                        }
                    }
                    if sorted_offsets.len() == hashes.len()
                        && source_lengths.len() == hashes.len()
                        && sorted_offsets.iter().all(|&o| o >= 0)
                        && source_lengths.iter().all(|&l| l > 0)
                    {
                        spans = Some(
                            sorted_offsets
                                .into_iter()
                                .zip(source_lengths)
                                .map(|(off, len)| (off as usize, len as usize))
                                .collect(),
                        );
                    }
                } else {
                    return Err(invalid(
                        "entry.cache_route received modality_count > 0 without encoded modality inputs or local media_layout",
                    ));
                }
            }

            let sequence_hash_ids = build_sequence_hash_ids_with_spans(
                &raw_tokens,
                pad_token_id,
                &hashes,
                &lens,
                spans.as_deref(),
            )?;

            let live_sched = discovery.as_ref().map(|d| d.scheduling_config_arc());
            let top_k = live_sched
                .as_ref()
                .map(|s| s.cache_affinity.top_k)
                .unwrap_or(cfg.top_k);
            let probe_timeout_ms = live_sched
                .as_ref()
                .map(|s| s.cache_affinity.probe_timeout_ms)
                .unwrap_or(cfg.probe_timeout_ms);
            // Respect the single authoritative `OMNI_FLOW_REDIS_MACRO_PAGE_TOKENS`
            // (synced with MM daemon) before falling back to scheduling / node config.
            let env_macro_page_tokens = std::env::var("OMNI_FLOW_REDIS_MACRO_PAGE_TOKENS")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok());
            let macro_page_tokens = env_macro_page_tokens
                .or_else(|| {
                    live_sched
                        .as_ref()
                        .map(|s| s.cache_affinity.macro_page_tokens)
                        .filter(|&v| v > 0)
                })
                .or_else(|| (cfg.macro_page_tokens > 0).then_some(cfg.macro_page_tokens));
            let session_routing_enabled = live_sched
                .as_ref()
                .map(|s| s.cache_affinity.session_routing_enabled)
                .unwrap_or(cfg.session_routing_enabled);

            let mut target_roles = vec![cfg.short_prefill_role.clone(), cfg.decode_role.clone()];
            let mut role_interfaces = BTreeMap::new();
            let mut role_load_balances = BTreeMap::new();
            role_interfaces.insert(cfg.short_prefill_role.clone(), cfg.primary_interface.clone());
            role_interfaces.insert(cfg.decode_role.clone(), cfg.downstream_interface.clone());
            role_load_balances.insert(cfg.short_prefill_role.clone(), cfg.primary_lb());
            role_load_balances.insert(cfg.decode_role.clone(), cfg.downstream_lb());
            if let Some(long_r) = &cfg.long_prefill_role {
                target_roles.push(long_r.clone());
                role_interfaces.insert(long_r.clone(), cfg.secondary_interface.clone());
                role_load_balances.insert(long_r.clone(), cfg.secondary_lb());
            }

            let (by_role, first_page_id) = if let Some(reg) = &discovery {
                match reg
                    .query_cache_affinity_with_balances_async(
                        &cfg.namespace,
                        &cfg.parameter,
                        &cfg.revision,
                        &cfg.schema,
                        &cfg.component,
                        &sequence_hash_ids,
                        cfg.page_tokens,
                        &target_roles,
                        Some(top_k),
                        Some(probe_timeout_ms),
                        macro_page_tokens,
                        Some(request_key.session_id()),
                        session_routing_enabled,
                        Some(&role_interfaces),
                        Some(&role_load_balances),
                    )
                    .await
                {
                    Ok(out) => (out.by_role, out.first_page_id),
                    Err(_) => (BTreeMap::new(), None),
                }
            } else {
                (BTreeMap::new(), None)
            };
            if cancel.is_cancelled() {
                return Err(Error::Settled);
            }
            let prefix_route_key = first_page_id
                .or_else(|| {
                    sys_prompt_hash
                        .as_deref()
                        .map(|h| deterministic_route_seed_from_str("sys", h))
                })
                .or_else(|| {
                    let sid = request_key.session_id();
                    (!sid.is_empty()).then(|| deterministic_route_seed_from_str("sess", sid))
                });
            let affinity_ctx = RouteAffinityContext {
                system_prompt_hash: sys_prompt_hash,
                prefix_route_key,
            };

            let dispatch_outcome = policy
                .dispatch(RouteDispatchContext {
                    cfg: &cfg,
                    discovery: discovery.as_ref(),
                    scheduling: live_sched,
                    session_id: request_key.session_id(),
                    request_key: &request_key,
                    total_tokens: sequence_hash_ids.len(),
                    by_role: &by_role,
                    affinity: Some(&affinity_ctx),
                })
                .await?;
            if cancel.is_cancelled() {
                return Err(Error::Settled);
            }

            let branch = dispatch_outcome.branch;
            let logical_gp = cfg.logical_global_parameter();
            let mut active_param_roles = Map::new();
            active_param_roles.insert(
                logical_gp.to_owned(),
                json!(dispatch_outcome.active_parameter_roles),
            );
            if logical_gp != cfg.parameter {
                active_param_roles.insert(
                    cfg.parameter.clone(),
                    json!(dispatch_outcome.active_parameter_roles),
                );
            }
            let mut parameter_subscriptions = Map::new();
            if !dispatch_outcome.role_subscriptions.is_empty() {
                let subs_val = Value::Object(dispatch_outcome.role_subscriptions);
                parameter_subscriptions.insert(logical_gp.to_owned(), subs_val.clone());
                if logical_gp != cfg.parameter {
                    parameter_subscriptions.insert(cfg.parameter.clone(), subs_val);
                }
            }

            let mut excluded_target_roles: Vec<Value> = Vec::new();
            if let Some(long_role) = cfg.long_prefill_role.as_deref().filter(|role| !role.is_empty()) {
                if branch == "short" && long_role != cfg.short_prefill_role {
                    excluded_target_roles.push(Value::String(long_role.to_owned()));
                } else if branch == "long" && cfg.short_prefill_role != long_role {
                    excluded_target_roles.push(Value::String(cfg.short_prefill_role.clone()));
                }
            }
            let mut pinned_targets = dispatch_outcome.pinned_targets;
            if modality_count > 0 {
                if !pinned_targets.contains_key(&dispatch_outcome.selected_producer_role) {
                    if let Some(ev) = dispatch_outcome.selected_eval.as_ref() {
                        pinned_targets.insert(ev.role.clone(), candidate_to_pin_json(ev));
                    }
                }
                if let Some(prod_pin) = pinned_targets
                    .get_mut(&dispatch_outcome.selected_producer_role)
                    .and_then(Value::as_object_mut)
                {
                    prod_pin.insert("strict".into(), Value::Bool(true));
                }
            }
            let mut hints = json!({
                "schema": "cache_affinity_hints/v1",
                "parameter": cfg.parameter,
                "global_parameter": logical_gp,
                "page_tokens": cfg.page_tokens,
                "macro_page_tokens": macro_page_tokens.unwrap_or(0),
                "total_tokens": sequence_hash_ids.len(),
                "branch": branch,
                "reason": dispatch_outcome.reason,
                "dispatch_policy": policy.name(),
                "selected_producer_role": dispatch_outcome.selected_producer_role,
                "secondary_dispatched": dispatch_outcome.secondary_dispatched,
                "transfer_downstream_to_selected": dispatch_outcome.transfer_downstream_to_selected,
                "active_parameter_roles": active_param_roles,
                "parameter_subscriptions": parameter_subscriptions,
                "by_role": by_role,
            });
            if !excluded_target_roles.is_empty() {
                if let Some(obj) = hints.as_object_mut() {
                    obj.insert(
                        "excluded_target_roles".into(),
                        Value::Array(excluded_target_roles),
                    );
                }
            }
            if !pinned_targets.is_empty() {
                if let Some(obj) = hints.as_object_mut() {
                    obj.insert(
                        "pinned_targets".into(),
                        Value::Object(pinned_targets),
                    );
                }
            }
            if let Some(primary) = &dispatch_outcome.primary_eval {
                if let Some(obj) = hints.as_object_mut() {
                    obj.insert(
                        "primary_evaluation".into(),
                        json!({
                            "role": primary.role,
                            "matched_tokens": primary.matched_tokens,
                            "uncached_tokens": primary.uncached_tokens,
                            "hit_ratio": primary.hit_ratio,
                            "busy_ratio": primary.busy_ratio,
                        }),
                    );
                }
            }
            if modality_count > 0
                && !sequence_hash_ids.is_empty()
                && cfg.page_tokens > 0
                && !dispatch_outcome.selected_producer_role.is_empty()
            {
                if let Ok(prefetch_page_ids) =
                    omni_flow_data_flow_v2::global_param::sequence::content::derive_page_ids(
                        &sequence_hash_ids,
                        cfg.page_tokens,
                        None,
                    )
                {
                    if !prefetch_page_ids.is_empty() {
                        if let Some(obj) = hints.as_object_mut() {
                            obj.insert(
                                omni_native_runtime::limits::EARLY_KV_PREFETCH_HINT_KEY.into(),
                                json!({
                                    "target_role": dispatch_outcome.selected_producer_role,
                                    "page_size": cfg.page_tokens,
                                    "total_tokens": sequence_hash_ids.len(),
                                    "page_ids": prefetch_page_ids,
                                }),
                            );
                        }
                    }
                }
            }

            let mut out = Fields::new();
            out.insert(
                "joined_hash_ids".into(),
                Value::Array(
                    sequence_hash_ids
                        .iter()
                        .map(|&v| json!(v as i64))
                        .collect(),
                ),
            );
            out.insert("cache_affinity_hints".into(), hints);
            out.insert("route_branch".into(), Value::String(branch.into()));
            if branch == "long" {
                out.insert("to_long_prefill".into(), Value::Bool(true));
            } else {
                out.insert("to_short_prefill".into(), Value::Bool(true));
            }
            if modality_count == 0 {
                out.insert(format!("to_{branch}_prefill_text"), Value::Bool(true));
            }
            let defer_encode_items = modality_count > 0
                && !params.contains_key("image_emb")
                && (params.contains_key("image_url") || params.contains_key("image"));
            let mut encode_items: Vec<Fields> = Vec::new();
            if defer_encode_items {
                const ENCODE_ITEM_FIELDS: [&str; 7] = [
                    "image",
                    "image_url",
                    "modality_hash_id",
                    "modality_token_len",
                    "modality_offset",
                    "modality_source_length",
                    "pad_token_id",
                ];
                let field_lists: Vec<(&str, Vec<Value>)> = ENCODE_ITEM_FIELDS
                    .iter()
                    .filter_map(|&field_name| {
                        if field_name == "modality_hash_id" {
                            if let Some(ref vals) = local_computed_hashes {
                                return Some((field_name, vals.clone()));
                            }
                        }
                        if field_name == "modality_token_len" {
                            if let Some(ref vals) = local_computed_lens {
                                return Some((field_name, vals.clone()));
                            }
                        }
                        let raw = params.get(field_name)?;
                        let values = unwrap_list(raw)
                            .into_iter()
                            .cloned()
                            .collect::<Vec<_>>();
                        (!values.is_empty()).then_some((field_name, values))
                    })
                    .collect();
                for item_idx in 0..modality_count {
                    let mut item_fields = Fields::new();
                    for (field_name, values) in &field_lists {
                        let selected_val = values
                            .get(item_idx)
                            .or_else(|| (values.len() == 1).then(|| &values[0]));
                        if let Some(val) = selected_val {
                            if !val.is_null() {
                                item_fields.insert((*field_name).to_owned(), val.clone());
                            }
                        }
                    }
                    if !item_fields.is_empty() {
                        encode_items.push(item_fields);
                    }
                }
            }
            for (k, v) in params {
                if v.is_null() || out.contains_key(&k) || k.starts_with('_') {
                    continue;
                }
                if defer_encode_items
                    && matches!(
                        k.as_str(),
                        "image"
                            | "image_url"
                            | "hash_id"
                            | "modality_hash_id"
                            | "modality_token_len"
                            | "modality_offset"
                            | "modality_source_length"
                            | "pad_token_id"
                    )
                {
                    continue;
                }
                out.insert(k, flatten_forward_value(v));
            }
            emit(out).await?;
            for item_fields in encode_items {
                emit(item_fields).await?;
            }
            Ok(())
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_modality_runs_and_evaluates_json_branch_rules() {
        let seq = build_sequence_hash_ids(&[1, 99, 99, 2], Some(99), &[1234], &[3]).unwrap();
        assert_eq!(seq.len(), 5);
        assert_eq!(seq[0], 1);
        assert_eq!(seq[4], 2);
        assert_ne!(seq[1], seq[2]);

        let mut by_role = BTreeMap::new();
        by_role.insert(
            "llm_prefill".into(),
            vec![RoleAffinityHit {
                endpoint: "10.0.0.1:1000".into(),
                matched_tokens: 256,
                device_tokens: 256,
                host_tokens: 0,
                file_tokens: 0,
                uncached_tokens: 744,
            }],
        );
        let br = json!({
            "default_branch": "short",
            "rules": [
                {"name": "warm_short", "branch": "short", "when": {"min_short_hit_ratio": 0.7}},
                {"name": "long_cold", "branch": "long", "when": {"min_uncached_tokens": 513}}
            ]
        });
        let (branch, reason) = decide_branch(
            1000,
            &by_role,
            "llm_prefill",
            Some("llm_prefill_long"),
            512,
            0.70,
            br.as_object(),
        );
        assert_eq!(branch, "long");
        assert_eq!(reason, "long_cold");
    }

    #[test]
    fn secondary_dispatch_respects_primary_evaluation_metrics_and_pin_transfer_modes() {
        let mut by_role = BTreeMap::new();
        by_role.insert(
            "llm_prefill".into(),
            vec![RoleAffinityHit {
                endpoint: "10.0.0.1:1000".into(),
                matched_tokens: 768,
                device_tokens: 768,
                host_tokens: 0,
                file_tokens: 0,
                uncached_tokens: 232,
            }],
        );
        let primary_eval = RoleRouteEvaluation {
            role: "llm_prefill".into(),
            interface: "generate".into(),
            selected: omni_flow_control::discovery::utils::RoleRouteCandidate {
                role: "llm_prefill".into(),
                instance_id: "p0".into(),
                boot_id: "b0".into(),
                ip: "10.0.0.1".into(),
                port: 1000,
                dp_idx: 0,
                ipc_path: None,
            },
            policy_name: Some("load_balance.requests_kv_prefix.v1".into()),
            matched_tokens: 768,
            device_tokens: 768,
            host_tokens: 0,
            uncached_tokens: 232,
            hit_ratio: 0.768,
            running_requests: 2,
            queued_requests: 0,
            max_running_requests: 10,
            busy_ratio: 0.20,
            waiting_downstream: 0,
            self_busy_ratio: 0.20,
            pending_commit: None,
        };
        let decode_eval = RoleRouteEvaluation {
            role: "llm".into(),
            interface: "generate".into(),
            selected: omni_flow_control::discovery::utils::RoleRouteCandidate {
                role: "llm".into(),
                instance_id: "d0".into(),
                boot_id: "bd0".into(),
                ip: "10.0.0.2".into(),
                port: 2000,
                dp_idx: 0,
                ipc_path: None,
            },
            policy_name: Some("load_balance.requests_kv_prefix.v1".into()),
            matched_tokens: 512,
            device_tokens: 512,
            host_tokens: 0,
            uncached_tokens: 488,
            hit_ratio: 0.512,
            running_requests: 1,
            queued_requests: 0,
            max_running_requests: 10,
            busy_ratio: 0.10,
            waiting_downstream: 0,
            self_busy_ratio: 0.10,
            pending_commit: None,
        };
        let sec = SecondaryDispatchConfig::default();
        // Warm primary hit stays on primary
        let (b1, r1) = decide_secondary_dispatch(
            1000,
            &by_role,
            "llm_prefill",
            Some("llm_prefill_long"),
            Some(&primary_eval),
            &sec,
            None,
        );
        assert_eq!(b1, "short");
        assert_eq!(r1, "warm_primary_cache_hit");

        // Primary overloaded -> overflows to secondary even if cache is warm
        let mut overloaded = primary_eval.clone();
        overloaded.busy_ratio = 1.25;
        overloaded.self_busy_ratio = 1.25;
        let (b2, r2) = decide_secondary_dispatch(
            1000,
            &by_role,
            "llm_prefill",
            Some("llm_prefill_long"),
            Some(&overloaded),
            &sec,
            None,
        );
        assert_eq!(b2, "long");
        assert_eq!(r2, "primary_busy_overflow");

        // Primary full only due to downstream backpressure (waiting_downstream=8/10, self_busy=0.20)
        // must NOT trigger primary_busy_overflow into secondary.
        let mut backpressured = primary_eval.clone();
        backpressured.running_requests = 10;
        backpressured.waiting_downstream = 8;
        backpressured.busy_ratio = 1.0;
        backpressured.self_busy_ratio = 0.20;
        let (b_bp, r_bp) = decide_secondary_dispatch(
            1000,
            &by_role,
            "llm_prefill",
            Some("llm_prefill_long"),
            Some(&backpressured),
            &sec,
            None,
        );
        assert_eq!(b_bp, "short");
        assert_eq!(r_bp, "warm_primary_cache_hit");

        // High-hit ultra-long prompt (16K total, 75% hit -> 4000 uncached > 512)
        // must NOT stall short prefill when uncached tail exceeds the hard cap.
        let mut tight_sec = SecondaryDispatchConfig::default();
        tight_sec.max_primary_uncached_tokens = 512;
        tight_sec.min_primary_hit_ratio = 0.70;
        let mut long_warm_eval = primary_eval.clone();
        long_warm_eval.matched_tokens = 12_000;
        long_warm_eval.device_tokens = 12_000;
        long_warm_eval.uncached_tokens = 4_000;
        long_warm_eval.hit_ratio = 0.75;
        let (b_lw, r_lw) = decide_secondary_dispatch(
            16_000,
            &BTreeMap::new(),
            "llm_prefill",
            Some("llm_prefill_long"),
            Some(&long_warm_eval),
            &tight_sec,
            None,
        );
        assert_eq!(b_lw, "long");
        assert_eq!(r_lw, "secondary_uncached_overflow");

        // Explicit warm_max_primary_uncached_tokens grants a bounded allowance
        // for high-hit warm requests while still protecting against larger tails.
        tight_sec.warm_max_primary_uncached_tokens = Some(1024);
        let mut mid_warm_eval = primary_eval.clone();
        mid_warm_eval.matched_tokens = 4_000;
        mid_warm_eval.device_tokens = 4_000;
        mid_warm_eval.uncached_tokens = 800;
        mid_warm_eval.hit_ratio = 4000.0 / 4800.0;
        let (b_mw, r_mw) = decide_secondary_dispatch(
            4_800,
            &BTreeMap::new(),
            "llm_prefill",
            Some("llm_prefill_long"),
            Some(&mid_warm_eval),
            &tight_sec,
            None,
        );
        assert_eq!(b_mw, "short");
        assert_eq!(r_mw, "warm_primary_cache_hit");
        let (b_lw2, r_lw2) = decide_secondary_dispatch(
            16_000,
            &BTreeMap::new(),
            "llm_prefill",
            Some("llm_prefill_long"),
            Some(&long_warm_eval),
            &tight_sec,
            None,
        );
        assert_eq!(b_lw2, "long");
        assert_eq!(r_lw2, "secondary_uncached_overflow");

        // Joint pre-binding mode pins both producer & downstream consumer
        let pinned_joint = build_pinned_targets(true, false, Some(&primary_eval), Some(&decode_eval), true);
        assert!(pinned_joint.contains_key("llm_prefill"));
        assert!(pinned_joint.contains_key("llm"));
        assert_eq!(pinned_joint["llm_prefill"]["eval_committed"], json!(true));
        assert_eq!(pinned_joint["llm"]["eval_noted"], json!(true));
        assert_eq!(pinned_joint["llm"]["eval_committed"], json!(true));

        // Transfer mode pins only producer so downstream consumer runs live at execution hop
        let pinned_transfer = build_pinned_targets(true, true, Some(&primary_eval), Some(&decode_eval), true);
        assert!(pinned_transfer.contains_key("llm_prefill"));
        assert_eq!(pinned_transfer["llm_prefill"]["eval_noted"], json!(true));
        assert_eq!(pinned_transfer["llm_prefill"]["eval_committed"], json!(true));
        assert!(!pinned_transfer.contains_key("llm"));

        // Explicit per-role upstream/downstream subscription table emitted by Entry
        let subs_joint = build_chain_role_subscriptions(
            "llm_prefill",
            "llm",
            Some(&primary_eval),
            Some(&decode_eval),
            true,
            false,
        );
        assert_eq!(subs_joint["llm_prefill"]["upstream"], json!([]));
        assert_eq!(subs_joint["llm_prefill"]["downstream"][0]["role"], "llm");
        assert_eq!(subs_joint["llm_prefill"]["downstream"][0]["instance_id"], "d0");
        assert_eq!(subs_joint["llm"]["upstream"][0]["role"], "llm_prefill");
        assert_eq!(subs_joint["llm"]["upstream"][0]["instance_id"], "p0");
        assert_eq!(subs_joint["llm"]["downstream"], json!([]));

        let subs_transfer = build_chain_role_subscriptions(
            "llm_prefill",
            "llm",
            Some(&primary_eval),
            Some(&decode_eval),
            true,
            true,
        );
        assert_eq!(subs_transfer["llm_prefill"]["downstream"][0]["role"], "llm");
        assert!(subs_transfer["llm_prefill"]["downstream"][0].get("instance_id").is_none());
        assert_eq!(subs_transfer["llm"]["upstream"][0]["instance_id"], "p0");

        // When secondary (long) prefill role is unconfigured, custom JSON rules
        // targeting "long" must fall back cleanly to the primary (short) prefill role.
        let mut sec_json_long = sec.clone();
        sec_json_long.rules = json!({
            "default_branch": "long",
            "rules": [{"name": "always_long", "branch": "long", "when": {"min_total_tokens": 1}}]
        });
        let (b_fallback, r_fallback) = decide_secondary_dispatch(
            4096,
            &BTreeMap::new(),
            "llm_prefill",
            None,
            Some(&primary_eval),
            &sec_json_long,
            None,
        );
        assert_eq!(b_fallback, "short");
        assert_eq!(r_fallback, "secondary_role_unconfigured");
    }

    #[test]
    fn invalid_modality_spans_fail_closed_and_busy_overflow_reject_reason_is_preserved() {
        // Out-of-bounds span must error instead of silently falling back to pad scan.
        let err = build_sequence_hash_ids_with_spans(
            &[1, 99, 2],
            Some(99),
            &[1234],
            &[2],
            Some(&[(2, 5)]),
        );
        assert!(err.is_err());

        // Overlapping spans must error.
        let overlap = build_sequence_hash_ids_with_spans(
            &[1, 99, 99, 99, 2],
            Some(99),
            &[1234, 5678],
            &[2, 2],
            Some(&[(1, 2), (2, 2)]),
        );
        assert!(overlap.is_err());

        // Valid explicit spans still expand accurately.
        let ok = build_sequence_hash_ids_with_spans(
            &[1, 99, 99, 2],
            None,
            &[1234],
            &[3],
            Some(&[(1, 2)]),
        )
        .unwrap();
        assert_eq!(ok.len(), 5);
        assert_eq!(ok[0], 1);
        assert_eq!(ok[4], 2);

        let mk_eval = |role: &str, busy: f64| RoleRouteEvaluation {
            role: role.into(),
            interface: "generate".into(),
            selected: omni_flow_control::discovery::utils::RoleRouteCandidate {
                role: role.into(),
                instance_id: "i0".into(),
                boot_id: "b0".into(),
                ip: "10.0.0.1".into(),
                port: 1000,
                dp_idx: 0,
                ipc_path: None,
            },
            policy_name: None,
            matched_tokens: 0,
            device_tokens: 0,
            host_tokens: 0,
            uncached_tokens: 100,
            hit_ratio: 0.0,
            running_requests: 1,
            queued_requests: 0,
            max_running_requests: 10,
            busy_ratio: busy,
            waiting_downstream: 0,
            self_busy_ratio: busy,
            pending_commit: None,
        };
        assert!(should_reject_busy_overflow(
            "primary_busy_overflow",
            Some(&mk_eval("llm_prefill", 0.8)),
            Some(&mk_eval("llm_prefill_long", 0.9)),
        ));
        assert!(!should_reject_busy_overflow(
            "primary_busy_overflow",
            Some(&mk_eval("llm_prefill", 0.8)),
            Some(&mk_eval("llm_prefill_long", 0.3)),
        ));
    }

    #[test]
    fn unwraps_transport_adapter_inline_and_physical_descriptors() {
        let inline_tokens = json!([{
            "__omni_transport_adapter_v1__": "omni.tensor-meta/v1",
            "value": {
                "shape": [3],
                "dtype": "torch.int64",
                "device": "cpu",
                "value": [10, 20, 30],
                "source": null,
                "is_tensor": true
            }
        }]);
        assert!(!has_physical_source(&inline_tokens));
        assert_eq!(extract_int_vec(&inline_tokens).unwrap(), vec![10, 20, 30]);

        let physical_tokens = json!([{
            "__omni_transport_adapter_v1__": "omni.tensor-meta/v1",
            "value": {
                "shape": [3],
                "dtype": "torch.int64",
                "device": "cpu",
                "value": null,
                "source": {"name": "tmp_0", "endpoint": "local"},
                "is_tensor": true
            }
        }]);
        assert!(has_physical_source(&physical_tokens));

        let scalar_adapter = json!({
            "__omni_transport_adapter_v1__": "omni.tensor-meta/v1",
            "value": {
                "shape": [],
                "dtype": "json",
                "device": "cpu",
                "value": 2,
                "source": null,
                "is_tensor": false
            }
        });
        assert_eq!(value_to_i64(&scalar_adapter), Some(2));
    }

    #[test]
    fn effective_secondary_config_honors_node_cfg_and_unified_8192_default() {
        let default_sched = SchedulingConfig::default();
        assert_eq!(default_sched.secondary_dispatch.max_primary_uncached_tokens, 8192);

        let default_cfg = CacheRouteConfig::default();
        let sec_default = effective_secondary_config(&default_cfg, Some(&default_sched));
        assert_eq!(sec_default.max_primary_uncached_tokens, 8192);

        let mut node_cfg = CacheRouteConfig::default();
        node_cfg.short_max_uncached_tokens = 2048;
        node_cfg.warm_hit_ratio_threshold = 0.60;
        let sec_node = effective_secondary_config(&node_cfg, Some(&default_sched));
        assert_eq!(sec_node.max_primary_uncached_tokens, 2048);
        assert!((sec_node.min_primary_hit_ratio - 0.60).abs() < 1e-9);

        let mut live_sched = SchedulingConfig::default();
        live_sched.secondary_dispatch.max_primary_uncached_tokens = 1024;
        let sec_live = effective_secondary_config(&node_cfg, Some(&live_sched));
        assert_eq!(sec_live.max_primary_uncached_tokens, 1024);
    }

    #[test]
    fn busy_overflow_guard_blocks_overflow_when_secondary_is_equally_or_more_busy() {
        use omni_flow_control::discovery::RoleRouteCandidate;
        let mk_eval = |role: &str, busy: f64| RoleRouteEvaluation {
            role: role.into(),
            interface: "generate".into(),
            selected: RoleRouteCandidate {
                role: role.into(),
                instance_id: format!("{role}-0"),
                boot_id: "b0".into(),
                ip: "10.0.0.1".into(),
                port: 10001,
                dp_idx: 0,
                ipc_path: None,
            },
            policy_name: None,
            matched_tokens: 0,
            device_tokens: 0,
            host_tokens: 0,
            uncached_tokens: 1024,
            hit_ratio: 0.0,
            running_requests: 1,
            queued_requests: 0,
            max_running_requests: 10,
            busy_ratio: busy,
            waiting_downstream: 0,
            self_busy_ratio: busy,
            pending_commit: None,
        };
        let primary = mk_eval("llm_prefill", 0.90);
        let busier_secondary = mk_eval("llm_prefill_long", 0.95);
        let equal_secondary = mk_eval("llm_prefill_long", 0.90);
        let idle_secondary = mk_eval("llm_prefill_long", 0.30);

        assert!(should_reject_busy_overflow("primary_busy_overflow", Some(&primary), Some(&busier_secondary)));
        assert!(should_reject_busy_overflow("primary_busy_overflow", Some(&primary), Some(&equal_secondary)));
        assert!(!should_reject_busy_overflow("primary_busy_overflow", Some(&primary), Some(&idle_secondary)));
        assert!(!should_reject_busy_overflow("uncached_tokens_exceeded", Some(&primary), Some(&busier_secondary)));
    }

    #[test]
    fn decide_secondary_dispatch_handles_primary_unavailable_dual_busy_and_secondary_cache_hit() {
        use omni_flow_control::discovery::RoleRouteCandidate;
        let mut sec = SecondaryDispatchConfig::default();
        sec.enabled = true;
        sec.max_primary_uncached_tokens = 1000;
        sec.min_primary_hit_ratio = 0.70;
        sec.max_primary_busy_ratio = 0.80;

        let empty_hits: BTreeMap<String, Vec<RoleAffinityHit>> = BTreeMap::new();
        // 1. Secondary dispatch disabled -> stays on primary ("short").
        let mut sec_disabled = sec.clone();
        sec_disabled.enabled = false;
        let (branch, reason) = decide_secondary_dispatch(
            4000,
            &empty_hits,
            "llm_prefill",
            Some("llm_prefill_long"),
            None,
            &sec_disabled,
            None,
        );
        assert_eq!(branch, "short");
        assert_eq!(reason, "secondary_dispatch_disabled");

        // 2. Dual-busy long prompt (uncached > max_primary_uncached_tokens) stays on "long"
        //    with "uncached_tokens_exceeded", NOT "primary_busy_overflow" (which would invert to short).
        let busy_primary = RoleRouteEvaluation {
            role: "llm_prefill".into(),
            interface: "generate".into(),
            selected: RoleRouteCandidate {
                role: "llm_prefill".into(),
                instance_id: "short-0".into(),
                boot_id: "b0".into(),
                ip: "10.0.0.1".into(),
                port: 10001,
                dp_idx: 0,
                ipc_path: None,
            },
            policy_name: None,
            matched_tokens: 0,
            device_tokens: 0,
            host_tokens: 0,
            uncached_tokens: 4000,
            hit_ratio: 0.0,
            running_requests: 8,
            queued_requests: 2,
            max_running_requests: 8,
            busy_ratio: 1.0,
            waiting_downstream: 0,
            self_busy_ratio: 1.0,
            pending_commit: None,
        };
        let (branch2, reason2) = decide_secondary_dispatch(
            4000,
            &empty_hits,
            "llm_prefill",
            Some("llm_prefill_long"),
            Some(&busy_primary),
            &sec,
            None,
        );
        assert_eq!(branch2, "long");
        assert_eq!(reason2, "secondary_uncached_overflow");
        assert!(!should_reject_busy_overflow(&reason2, Some(&busy_primary), Some(&busy_primary)));

        // 3. Secondary cache hit for long prompt where secondary holds cached prefix.
        let mut hits = BTreeMap::new();
        hits.insert(
            "llm_prefill_long".to_owned(),
            vec![RoleAffinityHit {
                endpoint: "10.0.0.2:10002".into(),
                matched_tokens: 1500,
                device_tokens: 1500,
                host_tokens: 0,
                file_tokens: 0,
                uncached_tokens: 500,
            }],
        );
        let (branch3, reason3) = decide_secondary_dispatch(
            2000,
            &hits,
            "llm_prefill",
            Some("llm_prefill_long"),
            None,
            &sec,
            None,
        );
        assert_eq!(branch3, "long");
        assert_eq!(reason3, "secondary_cache_hit");
    }

    #[test]
    fn build_sequence_hash_ids_with_spans_preserves_adjacent_images_and_literal_pad_tokens() {
        // Token 99 appears literally at index 0, followed by two adjacent images at [1..3] and [3..5].
        let tokens = [99, 99, 99, 99, 99, 7];
        let spans = [(1usize, 2usize), (3usize, 2usize)];
        let mix = |hash_val: u64, pos: u64| i128::from((hash_val ^ pos.wrapping_mul(2_654_435_761)) & 0x7FFF_FFFF);
        let out = build_sequence_hash_ids_with_spans(
            &tokens,
            Some(99),
            &[1001, 2002],
            &[2, 2],
            Some(&spans),
        )
        .unwrap();
        assert_eq!(out[0], 99, "literal pad token outside modality spans must stay untouched");
        assert_eq!(out[1], mix(1001, 0));
        assert_eq!(out[2], mix(1001, 1));
        assert_eq!(out[3], mix(2002, 0));
        assert_eq!(out[4], mix(2002, 1));
        assert_eq!(out[5], 7);
    }

    #[test]
    fn secondary_dispatch_deferred_commit_fallback_and_fail_fast_with_live_registry() {
        use omni_flow_control::discovery::{
            load::{DpLoad, LoadReport},
            RegistryConfig, ServiceRegistry,
        };
        use omni_flow_control::protocol::RequestKey;

        struct Guard(std::process::Child);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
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
        let _guard = Guard(child);
        let url = format!("redis://127.0.0.1:{port}/0");
        let mut ready = false;
        for _ in 0..50 {
            if let Ok(probe_reg) = ServiceRegistry::new(RegistryConfig::new(
                "probe",
                "127.0.0.1",
                19000,
                1,
                &url,
            )) {
                if probe_reg.set_kv("probe:ready", "1", 5) {
                    ready = true;
                    break;
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        assert!(ready, "ephemeral redis-server failed to start");

        let mk_role = |role: &str, id: &str, ip: &str, rport: i64| -> ServiceRegistry {
            let mut cfg = RegistryConfig::new(role, ip, rport, 1, &url);
            cfg.boot_id = format!("boot-{id}");
            let reg = ServiceRegistry::new(cfg).unwrap();
            reg.heartbeat().unwrap();
            reg
        };
        let short_reg = mk_role("llm_prefill", "short-0", "10.1.0.1", 21001);
        let long_reg = mk_role("llm_prefill_long", "long-0", "10.1.0.2", 21002);
        let decode_reg = mk_role("llm", "dec-0", "10.1.0.3", 21003);

        let mut entry_cfg = RegistryConfig::new("entry", "127.0.0.1", 21000, 1, &url);
        entry_cfg.query_interval = 0.0;
        entry_cfg.scheduling.enabled = true;
        entry_cfg.scheduling.session_ttl_seconds = 60;
        entry_cfg.scheduling.secondary_dispatch.enabled = true;
        entry_cfg.scheduling.secondary_dispatch.max_primary_uncached_tokens = 512;
        entry_cfg.scheduling.secondary_dispatch.max_primary_busy_ratio = 0.80;
        entry_cfg.scheduling.secondary_dispatch.pin_evaluated_target = true;
        entry_cfg.scheduling.secondary_dispatch.transfer_downstream_route_to_selected = false;
        let entry_reg = ServiceRegistry::new(entry_cfg).unwrap();

        let stateful_session = LoadBalanceSpec::Session {
            route_key: "req.session_id".into(),
            keep_sequential_order: true,
            session_ttl_seconds: Some(60),
        };
        let route_cfg = CacheRouteConfig {
            short_prefill_role: "llm_prefill".into(),
            long_prefill_role: Some("llm_prefill_long".into()),
            decode_role: "llm".into(),
            short_max_uncached_tokens: 512,
            primary_load_balance: Some(stateful_session.clone()),
            secondary_load_balance: Some(stateful_session.clone()),
            downstream_load_balance: Some(stateful_session.clone()),
            ..CacheRouteConfig::default()
        };
        let empty_hits: BTreeMap<String, Vec<RoleAffinityHit>> = BTreeMap::new();
        let sched = entry_reg.scheduling_config_arc();

        // Case 1: Long prompt routes to llm_prefill_long; only llm_prefill_long & llm are committed.
        let rk1 = RequestKey::new("sess-long-1", "gc-1").unwrap();
        let out1 = omni_native_runtime::task::block_on(SecondaryDispatchPolicy::default().dispatch(
            RouteDispatchContext {
                cfg: &route_cfg,
                discovery: Some(&entry_reg),
                scheduling: Some(sched.clone()),
                session_id: rk1.session_id(),
                request_key: &rk1,
                total_tokens: 2048,
                by_role: &empty_hits,
                affinity: None,
            },
        ))
        .unwrap();
        assert_eq!(out1.branch, "long");
        assert_eq!(out1.selected_producer_role, "llm_prefill_long");
        assert_eq!(out1.pinned_targets["llm_prefill_long"]["eval_committed"], json!(true));
        assert_eq!(out1.pinned_targets["llm"]["eval_committed"], json!(true));
        // Verify llm_prefill had NO session record committed in Redis (uncommitted primary dropped).
        assert!(
            entry_reg
                .get_kv("omni:lb:sess_cnt:llm_prefill::10.1.0.1:21001:0")
                .as_deref()
                .unwrap_or("0")
                == "0",
            "speculatively evaluated primary role must not persist session count when secondary wins"
        );
        assert_eq!(
            entry_reg
                .get_kv("omni:lb:sess_cnt:llm_prefill_long::10.1.0.2:21002:0")
                .as_deref(),
            Some("1"),
            "chosen secondary role must commit its session record"
        );

        // Case 2: Busy overflow rejected (long is busier than short) -> abandons long uncommitted, commits short.
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs_f64();
        let mk_load = |running: usize, max: i64| LoadReport {
            sequence: 1,
            sampled_at: now,
            running_requests: running,
            max_running_requests: max,
            queued_requests: 0,
            waiting_downstream: 0,
            metrics: Default::default(),
            interface_metrics: Default::default(),
            interface_digests: Default::default(),
            dp: BTreeMap::from([(
                "0".into(),
                DpLoad {
                    running_requests: running,
                    resources: json!({}),
                },
            )]),
        };
        short_reg
            .publish_load_report(mk_load(9, 10))
            .unwrap();
        long_reg
            .publish_load_report(mk_load(10, 10))
            .unwrap();
        let rk2 = RequestKey::new("sess-busy-reject", "gc-2").unwrap();
        let out2 = omni_native_runtime::task::block_on(SecondaryDispatchPolicy::default().dispatch(
            RouteDispatchContext {
                cfg: &route_cfg,
                discovery: Some(&entry_reg),
                scheduling: Some(sched.clone()),
                session_id: rk2.session_id(),
                request_key: &rk2,
                total_tokens: 128,
                by_role: &empty_hits,
                affinity: None,
            },
        ))
        .unwrap();
        assert_eq!(out2.branch, "short");
        assert_eq!(out2.reason, "primary_busy_overflow_secondary_busier");
        assert_eq!(
            entry_reg
                .get_kv("omni:lb:sess_cnt:llm_prefill_long::10.1.0.2:21002:0")
                .as_deref(),
            Some("1"),
            "rejected secondary evaluation must not increment secondary session count"
        );
        assert_eq!(
            entry_reg
                .get_kv("omni:lb:sess_cnt:llm_prefill::10.1.0.1:21001:0")
                .as_deref(),
            Some("1"),
            "retained primary role must commit its session record"
        );

        // Case 3: llm_prefill_long absent/unregistered -> no liveness interface needed,
        // routing returns None for long and falls back cleanly to llm_prefill.
        long_reg.stop().unwrap();
        let rk3 = RequestKey::new("sess-long-down", "gc-3").unwrap();
        let out3 = omni_native_runtime::task::block_on(SecondaryDispatchPolicy::default().dispatch(
            RouteDispatchContext {
                cfg: &route_cfg,
                discovery: Some(&entry_reg),
                scheduling: Some(sched.clone()),
                session_id: rk3.session_id(),
                request_key: &rk3,
                total_tokens: 4096,
                by_role: &empty_hits,
                affinity: None,
            },
        ))
        .unwrap();
        assert_eq!(out3.branch, "short");
        assert!(
            out3.reason.contains("fallback_secondary_unavailable"),
            "unexpected reason: {}",
            out3.reason
        );

        // Case 4: BOTH llm_prefill_long and llm_prefill unregistered -> MUST fail fast immediately.
        short_reg.stop().unwrap();
        let rk4 = RequestKey::new("sess-both-down", "gc-4").unwrap();
        let err_sec = omni_native_runtime::task::block_on(SecondaryDispatchPolicy::default().dispatch(
            RouteDispatchContext {
                cfg: &route_cfg,
                discovery: Some(&entry_reg),
                scheduling: Some(sched.clone()),
                session_id: rk4.session_id(),
                request_key: &rk4,
                total_tokens: 4096,
                by_role: &empty_hits,
                affinity: None,
            },
        ))
        .unwrap_err();
        assert!(
            err_sec.to_string().contains("no routable replica available"),
            "expected immediate fail-fast error, got: {err_sec}"
        );
        let err_pri = omni_native_runtime::task::block_on(PrimaryOnlyPolicy.dispatch(
            RouteDispatchContext {
                cfg: &route_cfg,
                discovery: Some(&entry_reg),
                scheduling: Some(sched.clone()),
                session_id: rk4.session_id(),
                request_key: &rk4,
                total_tokens: 128,
                by_role: &empty_hits,
                affinity: None,
            },
        ))
        .unwrap_err();
        assert!(
            err_pri.to_string().contains("no routable replica available"),
            "expected immediate fail-fast error for primary-only, got: {err_pri}"
        );

        // Case 5: Producer alive, joint downstream Decode role unregistered -> MUST fail fast
        // WITHOUT committing producer session state.
        short_reg.heartbeat().unwrap();
        decode_reg.stop().unwrap();
        let before_short_cnt = entry_reg
            .get_kv("omni:lb:sess_cnt:llm_prefill::10.1.0.1:21001:0")
            .unwrap_or_default();
        let rk5 = RequestKey::new("sess-decode-down", "gc-5").unwrap();
        let err_dec = omni_native_runtime::task::block_on(SecondaryDispatchPolicy::default().dispatch(
            RouteDispatchContext {
                cfg: &route_cfg,
                discovery: Some(&entry_reg),
                scheduling: Some(sched.clone()),
                session_id: rk5.session_id(),
                request_key: &rk5,
                total_tokens: 128,
                by_role: &empty_hits,
                affinity: None,
            },
        ))
        .unwrap_err();
        assert!(
            err_dec.to_string().contains("downstream role 'llm'"),
            "expected downstream role error, got: {err_dec}"
        );
        let after_short_cnt = entry_reg
            .get_kv("omni:lb:sess_cnt:llm_prefill::10.1.0.1:21001:0")
            .unwrap_or_default();
        assert_eq!(
            before_short_cnt, after_short_cnt,
            "producer must not be committed when joint downstream decode is unavailable"
        );
    }

    #[test]
    fn cache_route_emits_parallel_route_and_per_image_encode_frames_when_encode_is_downstream() {
        use omni_flow_control::protocol::RequestKey;
        use std::sync::Mutex;
        let forward = CacheRouteForward::new(CacheRouteConfig::default(), None, None).unwrap();
        let mut fields = Fields::new();
        fields.insert("full_text_ids".into(), json!([10, 99, 99, 20]));
        fields.insert("modality_count".into(), json!(2));
        fields.insert("image_count".into(), json!(2));
        fields.insert("request_step".into(), json!(0));
        fields.insert("image_url".into(), json!(["https://img/0.png", "https://img/1.png"]));
        fields.insert("modality_hash_id".into(), json!([1001, 1002]));
        fields.insert("modality_token_len".into(), json!([64, 64]));
        fields.insert("modality_offset".into(), json!([1, 2]));
        fields.insert("modality_source_length".into(), json!([1, 1]));
        fields.insert("pad_token_id".into(), json!([99, 99]));
        let emitted: Arc<Mutex<Vec<Fields>>> = Arc::new(Mutex::new(Vec::new()));
        let emitted_sink = emitted.clone();
        let invocation = ForwardInvocation {
            request: RequestKey::new("sess-mm", "gc-mm").unwrap(),
            node_key: "entry.interface.cache_route".into(),
            activation_id: "act-mm".into(),
            group_id: "grp-mm".into(),
            user_meta: Fields::new(),
            config: Fields::new(),
            activation_count_fields: vec![],
            passthrough_fields: vec![],
            base_path: vec![],
            cancellation: Default::default(),
        };
        let input = ActivationPayload::Mapping(fields);
        let emit: AsyncEmit = Arc::new(move |frame| {
            let sink = emitted_sink.clone();
            Box::pin(async move {
                sink.lock().unwrap().push(frame);
                Ok(())
            })
        });
        let fut = forward.start(input, &invocation, &mut |_| Ok(()), emit).unwrap();
        omni_native_runtime::task::block_on(fut).unwrap();
        let frames = emitted.lock().unwrap();
        assert_eq!(frames.len(), 3, "expected 1 route frame + 2 scalar encode frames");
        assert_eq!(frames[0].get("to_short_prefill"), Some(&json!(true)));
        assert!(!frames[0].contains_key("image_url"));
        assert!(!frames[0].contains_key("modality_hash_id"));
        assert_eq!(
            frames[0]["cache_affinity_hints"]["excluded_target_roles"],
            json!(["llm_prefill_long"])
        );
        let early_prefetch = frames[0]["cache_affinity_hints"]
            .get(omni_native_runtime::limits::EARLY_KV_PREFETCH_HINT_KEY)
            .expect("multimodal cache_route frame must attach compact early_kv_prefetch hint");
        assert_eq!(early_prefetch["target_role"], json!("llm_prefill"));
        let expected_page_tokens =
            omni_flow_control::hyperparams::discovery::CACHE_ROUTE_DEFAULT_PAGE_TOKENS;
        assert_eq!(early_prefetch["page_size"], json!(expected_page_tokens));
        assert_eq!(
            early_prefetch["total_tokens"],
            frames[0]["cache_affinity_hints"]["total_tokens"]
        );
        let expected_pages = omni_flow_data_flow_v2::global_param::sequence::content::derive_page_ids(
            &frames[0]["joined_hash_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| i128::from(v.as_i64().unwrap()))
                .collect::<Vec<_>>(),
            expected_page_tokens,
            None,
        )
        .unwrap();
        assert_eq!(early_prefetch["page_ids"], json!(expected_pages));
        assert_eq!(frames[1].get("image_url"), Some(&json!("https://img/0.png")));
        assert_eq!(frames[1].get("modality_hash_id"), Some(&json!(1001)));
        assert!(!frames[1].contains_key("to_short_prefill"));
        assert_eq!(frames[2].get("image_url"), Some(&json!("https://img/1.png")));
        assert_eq!(frames[2].get("modality_hash_id"), Some(&json!(1002)));
        assert!(!frames[2].contains_key("to_short_prefill"));
    }

    #[test]
    fn cache_route_local_rust_mode_computes_hash_and_token_len_from_png_header_without_inspect_meta() {
        use omni_flow_compute_entry::media_layout::MediaLayoutSpec;
        use omni_flow_control::protocol::RequestKey;
        use std::sync::Mutex;

        // Minimal valid 560x560 PNG header (signature + IHDR chunk)
        let mut png_header = vec![
            0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A,
            0x00, 0x00, 0x00, 0x0D, b'I', b'H', b'D', b'R',
        ];
        png_header.extend_from_slice(&560u32.to_be_bytes());
        png_header.extend_from_slice(&560u32.to_be_bytes());
        png_header.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
        let data_uri = format!(
            "data:image/png;base64,{}",
            base64::encode(&png_header)
        );

        let mut cfg = CacheRouteConfig::default();
        cfg.modality_meta_mode = "local_rust".into();
        cfg.media_layout = Some(MediaLayoutSpec::AspectGridWithNewlines {
            patch_size: 14,
            downsample_ratio: 2,
            min_pixels: 256 * 256,
            max_n_token: 1024,
            max_wh_ratio: Some(2.0),
            row_sep_tokens: 1,
            boundary_tokens: 2,
            apply_exif_orientation: false,
            processor_signature: String::new(),
        });
        let forward = CacheRouteForward::new(cfg, None, None).unwrap();
        let mut fields = Fields::new();
        fields.insert("full_text_ids".into(), json!([10, 99, 20]));
        fields.insert("modality_count".into(), json!(1));
        fields.insert("image_count".into(), json!(1));
        fields.insert("request_step".into(), json!(0));
        fields.insert("image".into(), json!([data_uri.clone()]));
        fields.insert("image_url".into(), json!(["local://img-560"]));
        fields.insert("modality_offset".into(), json!([1]));
        fields.insert("modality_source_length".into(), json!([1]));
        fields.insert("pad_token_id".into(), json!([99]));

        let emitted: Arc<Mutex<Vec<Fields>>> = Arc::new(Mutex::new(Vec::new()));
        let emitted_sink = emitted.clone();
        let invocation = ForwardInvocation {
            request: RequestKey::new("sess-local", "gc-local").unwrap(),
            node_key: "entry.interface.cache_route".into(),
            activation_id: "act-local".into(),
            group_id: "grp-local".into(),
            user_meta: Fields::new(),
            config: Fields::new(),
            activation_count_fields: vec![],
            passthrough_fields: vec![],
            base_path: vec![],
            cancellation: Default::default(),
        };
        let emit: AsyncEmit = Arc::new(move |frame| {
            let sink = emitted_sink.clone();
            Box::pin(async move {
                sink.lock().unwrap().push(frame);
                Ok(())
            })
        });
        let fut = forward
            .start(ActivationPayload::Mapping(fields), &invocation, &mut |_| Ok(()), emit)
            .unwrap();
        omni_native_runtime::task::block_on(fut).unwrap();
        let frames = emitted.lock().unwrap();
        assert_eq!(frames.len(), 2, "expected 1 route frame + 1 encode frame");
        // 2 text tokens + 422 image tokens = 424 total_tokens
        assert_eq!(frames[0]["cache_affinity_hints"]["total_tokens"], json!(424));
        assert_eq!(frames[1].get("modality_token_len"), Some(&json!(422)));
        assert_eq!(frames[1].get("image"), Some(&json!(data_uri)));
        assert_eq!(frames[1].get("image_url"), Some(&json!("local://img-560")));
        let expected_hid = omni_flow_compute_entry::media_layout::compute_modality_hash_id(
            "url:local://img-560",
            "",
        ) as i64;
        assert_eq!(
            frames[1].get("modality_hash_id").and_then(Value::as_i64),
            Some(expected_hid)
        );
    }

    #[test]
    fn cache_route_local_rust_resolves_multiple_images_and_emits_strict_pin_even_when_pin_disabled() {
        use omni_flow_compute_entry::media_layout::MediaLayoutSpec;
        use omni_flow_control::discovery::{RegistryConfig, ServiceRegistry};
        use omni_flow_control::protocol::RequestKey;
        use std::sync::Mutex;

        let make_png_uri = |w: u32, h: u32| -> String {
            let mut hdr = vec![
                0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A,
                0x00, 0x00, 0x00, 0x0D, b'I', b'H', b'D', b'R',
            ];
            hdr.extend_from_slice(&w.to_be_bytes());
            hdr.extend_from_slice(&h.to_be_bytes());
            hdr.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
            format!("data:image/png;base64,{}", base64::encode(&hdr))
        };

        struct Guard(std::process::Child);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let child = std::process::Command::new("redis-server")
            .args(["--port", &port.to_string(), "--save", "", "--appendonly", "no", "--bind", "127.0.0.1"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("redis-server available");
        let _guard = Guard(child);
        let url = format!("redis://127.0.0.1:{port}/0");
        for _ in 0..50 {
            if let Ok(r) = ServiceRegistry::new(RegistryConfig::new("probe", "127.0.0.1", 19100, 1, &url)) {
                if r.set_kv("p:ok", "1", 5) {
                    break;
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let mut p_cfg = RegistryConfig::new("llm_prefill", "10.2.0.1", 22001, 1, &url);
        p_cfg.boot_id = "boot-p0".into();
        let p_reg = ServiceRegistry::new(p_cfg).unwrap();
        p_reg.heartbeat().unwrap();
        let mut d_cfg = RegistryConfig::new("llm", "10.2.0.2", 22002, 1, &url);
        d_cfg.boot_id = "boot-d0".into();
        let d_reg = ServiceRegistry::new(d_cfg).unwrap();
        d_reg.heartbeat().unwrap();

        let mut e_cfg = RegistryConfig::new("entry", "127.0.0.1", 22000, 1, &url);
        e_cfg.query_interval = 0.0;
        e_cfg.scheduling.enabled = true;
        e_cfg.scheduling.secondary_dispatch.pin_evaluated_target = false;
        let entry_reg = ServiceRegistry::new(e_cfg).unwrap();

        let mut cfg = CacheRouteConfig::default();
        cfg.modality_meta_mode = "local_rust".into();
        cfg.media_layout = Some(MediaLayoutSpec::GridPatchMerge {
            patch_size: 16,
            spatial_merge_size: 2,
            min_pixels: 4 * 32 * 32,
            max_pixels: 16384 * 32 * 32,
            max_aspect_ratio: 200.0,
            extra_tokens: 0,
            apply_exif_orientation: false,
            processor_signature: String::new(),
        });
        let forward = CacheRouteForward::new(cfg, Some(entry_reg), None).unwrap();
        let mut fields = Fields::new();
        fields.insert("full_text_ids".into(), json!([1, 99, 2, 99, 3]));
        fields.insert("modality_count".into(), json!(2));
        fields.insert("image_count".into(), json!(2));
        fields.insert("request_step".into(), json!(0));
        fields.insert("image".into(), json!([make_png_uri(64, 64), make_png_uri(128, 128)]));
        fields.insert("image_url".into(), json!(["https://img/0.png", "https://img/1.png"]));
        fields.insert("modality_offset".into(), json!([1, 3]));
        fields.insert("modality_source_length".into(), json!([1, 1]));
        fields.insert("pad_token_id".into(), json!([99, 99]));

        let emitted: Arc<Mutex<Vec<Fields>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = emitted.clone();
        let inv = ForwardInvocation {
            request: RequestKey::new("sess-2img", "gc-2img").unwrap(),
            node_key: "entry.interface.cache_route".into(),
            activation_id: "act-2img".into(),
            group_id: "grp-2img".into(),
            user_meta: Fields::new(),
            config: Fields::new(),
            activation_count_fields: vec![],
            passthrough_fields: vec![],
            base_path: vec![],
            cancellation: Default::default(),
        };
        let emit: AsyncEmit = Arc::new(move |frame| {
            let s = sink.clone();
            Box::pin(async move {
                s.lock().unwrap().push(frame);
                Ok(())
            })
        });
        let fut = forward
            .start(ActivationPayload::Mapping(fields), &inv, &mut |_| Ok(()), emit)
            .unwrap();
        omni_native_runtime::task::block_on(fut).unwrap();
        let frames = emitted.lock().unwrap();
        assert_eq!(frames.len(), 3);
        assert_eq!(frames[1].get("modality_token_len"), Some(&json!(4)));
        assert_eq!(frames[2].get("modality_token_len"), Some(&json!(16)));
        assert_eq!(
            frames[0]["cache_affinity_hints"]["pinned_targets"]["llm_prefill"]["strict"],
            json!(true)
        );
    }

    #[test]
    fn secondary_dispatch_policy_supports_custom_branch_decider_override() {
        struct AlwaysLongOver512;
        impl BranchDecider for AlwaysLongOver512 {
            fn decide(&self, input: &BranchDecisionInput<'_>) -> (&'static str, String) {
                if input.total_tokens >= 512 && input.long_role.is_some() {
                    ("long", "custom_min_512".into())
                } else {
                    DefaultSecondaryBranchDecider.decide(input)
                }
            }
        }

        let cfg = CacheRouteConfig {
            short_prefill_role: "llm_prefill".into(),
            long_prefill_role: Some("llm_prefill_long".into()),
            decode_role: "llm".into(),
            short_max_uncached_tokens: 8192,
            ..CacheRouteConfig::default()
        };
        let policy = SecondaryDispatchPolicy::with_decider(Arc::new(AlwaysLongOver512));
        let empty_hits: BTreeMap<String, Vec<RoleAffinityHit>> = BTreeMap::new();
        let rk = omni_flow_control::protocol::RequestKey::new(
            "sess-custom-decider",
            "gc-custom-decider",
        )
        .unwrap();
        let out = omni_native_runtime::task::block_on(policy.dispatch(RouteDispatchContext {
            cfg: &cfg,
            discovery: None,
            scheduling: None,
            session_id: rk.session_id(),
            request_key: &rk,
            total_tokens: 600,
            by_role: &empty_hits,
            affinity: None,
        }))
        .unwrap();
        assert_eq!(out.branch, "long");
        assert_eq!(out.reason, "custom_min_512");
        assert_eq!(out.selected_producer_role, "llm_prefill_long");
        assert!(out.secondary_dispatched);
        assert_eq!(out.active_parameter_roles, vec!["llm_prefill_long", "llm"]);
        assert!(out.role_subscriptions.contains_key("llm_prefill_long"));
    }

    #[test]
    fn resolve_load_balance_specs_detects_graph_reverse_feedback_topology() {
        use omni_flow_control::graph::{
            compiler::compile_graph,
            model::{Dependency, Node, StructuredGraph},
        };

        let build_plan = |long_upstream: Value| -> Arc<CompiledGraph> {
            let gp = vec![json!({
                "name": "kv_cache",
                "params": {
                    "topology": {
                        "llm_prefill": { "upstream": [], "downstream": ["llm"] },
                        "llm_prefill_long": { "upstream": long_upstream, "downstream": ["llm"] },
                        "llm": { "upstream": ["llm_prefill", "llm_prefill_long"], "downstream": [] }
                    }
                }
            })];
            let start = Node::graph_call("entry", "run", vec![vec![Dependency::external("req")]]);
            let mut short_p = Node::interface(
                "llm_prefill",
                "generate",
                vec![vec![Dependency::new("entry.graph_call.run", "req", "req")]],
            );
            short_p.global_parameters = gp.clone();
            let mut long_p = Node::interface(
                "llm_prefill_long",
                "generate",
                vec![vec![Dependency::new("entry.graph_call.run", "req", "req")]],
            );
            long_p.global_parameters = gp.clone();
            let mut dec = Node::interface(
                "llm",
                "generate",
                vec![
                    vec![Dependency::new("llm_prefill.interface.generate", "out", "out")],
                    vec![Dependency::new("llm_prefill_long.interface.generate", "out", "out")],
                ],
            );
            dec.global_parameters = gp;
            let mut graph = StructuredGraph::default();
            graph.add_graph_call(start);
            for node in [short_p, long_p, dec] {
                graph.add_interface(node);
            }
            Arc::new(compile_graph(&graph).unwrap())
        };

        let mut cfg_with_feedback = CacheRouteConfig::default();
        let graphs_with = HashMap::from([("run".into(), build_plan(json!(["llm_prefill"])))]);
        cfg_with_feedback.resolve_load_balance_specs(&graphs_with);
        assert_eq!(cfg_with_feedback.secondary_feedback_to_primary, Some(true));
        assert!(cfg_with_feedback.effective_secondary_feedback_to_primary());

        let mut cfg_without_feedback = CacheRouteConfig::default();
        let graphs_without = HashMap::from([("run".into(), build_plan(json!([])))]);
        cfg_without_feedback.resolve_load_balance_specs(&graphs_without);
        assert_eq!(cfg_without_feedback.secondary_feedback_to_primary, Some(false));
        assert!(!cfg_without_feedback.effective_secondary_feedback_to_primary());
    }

    #[test]
    fn secondary_dispatch_reverse_feedback_pins_primary_and_commits_strategy_without_dispatch_load() {
        use omni_flow_control::discovery::{RegistryConfig, ServiceRegistry};
        use omni_flow_control::protocol::RequestKey;

        struct Guard(std::process::Child);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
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
        let _guard = Guard(child);
        let url = format!("redis://127.0.0.1:{port}/0");
        let mut ready = false;
        for _ in 0..50 {
            if let Ok(probe_reg) = ServiceRegistry::new(RegistryConfig::new(
                "probe",
                "127.0.0.1",
                19002,
                1,
                &url,
            )) {
                if probe_reg.set_kv("probe:fb", "1", 5) {
                    ready = true;
                    break;
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        assert!(ready, "ephemeral redis-server failed to start");

        let mk_role = |role: &str, id: &str, ip: &str, rport: i64| -> ServiceRegistry {
            let mut cfg = RegistryConfig::new(role, ip, rport, 1, &url);
            cfg.boot_id = format!("boot-{id}");
            let reg = ServiceRegistry::new(cfg).unwrap();
            reg.heartbeat().unwrap();
            reg
        };
        let short_0 = mk_role("llm_prefill", "short-0", "10.2.0.1", 22001);
        let short_1 = mk_role("llm_prefill", "short-1", "10.2.0.2", 22002);
        let _long_0 = mk_role("llm_prefill_long", "long-0", "10.2.0.3", 22003);
        let _decode_0 = mk_role("llm", "dec-0", "10.2.0.4", 22004);

        let mut entry_cfg = RegistryConfig::new("entry", "127.0.0.1", 22000, 1, &url);
        entry_cfg.query_interval = 0.0;
        entry_cfg.scheduling.enabled = true;
        entry_cfg.scheduling.session_ttl_seconds = 60;
        entry_cfg.scheduling.secondary_dispatch.enabled = true;
        entry_cfg.scheduling.secondary_dispatch.max_primary_uncached_tokens = 512;
        entry_cfg.scheduling.secondary_dispatch.pin_evaluated_target = true;
        entry_cfg.scheduling.secondary_dispatch.transfer_downstream_route_to_selected = false;
        let entry_reg = ServiceRegistry::new(entry_cfg).unwrap();
        let sched = entry_reg.scheduling_config_arc();
        let empty_hits: BTreeMap<String, Vec<RoleAffinityHit>> = BTreeMap::new();

        let stateful_session = LoadBalanceSpec::Session {
            route_key: "req.session_id".into(),
            keep_sequential_order: true,
            session_ttl_seconds: Some(60),
        };
        let route_cfg = CacheRouteConfig {
            short_prefill_role: "llm_prefill".into(),
            long_prefill_role: Some("llm_prefill_long".into()),
            decode_role: "llm".into(),
            short_max_uncached_tokens: 512,
            primary_load_balance: Some(stateful_session.clone()),
            secondary_load_balance: Some(stateful_session.clone()),
            downstream_load_balance: Some(stateful_session),
            secondary_feedback_to_primary: Some(true),
            ..CacheRouteConfig::default()
        };

        let rk1 = RequestKey::new("sess-fb-1", "gc-fb-1").unwrap();
        let out1 = omni_native_runtime::task::block_on(SecondaryDispatchPolicy::default().dispatch(
            RouteDispatchContext {
                cfg: &route_cfg,
                discovery: Some(&entry_reg),
                scheduling: Some(sched.clone()),
                session_id: rk1.session_id(),
                request_key: &rk1,
                total_tokens: 2048,
                by_role: &empty_hits,
                affinity: None,
            },
        ))
        .unwrap();
        assert_eq!(out1.branch, "long");
        let pinned_short_1 = out1.primary_eval.as_ref().expect("primary_eval");
        let upstream_1 = out1.role_subscriptions["llm_prefill_long"]["upstream"]
            .as_array()
            .expect("upstream array");
        assert_eq!(upstream_1.len(), 1);
        assert_eq!(upstream_1[0]["role"], "llm_prefill");
        assert_eq!(upstream_1[0]["instance_id"], pinned_short_1.selected.instance_id);
        assert_eq!(upstream_1[0]["boot_id"], pinned_short_1.selected.boot_id);
        assert_eq!(upstream_1[0]["ip"], pinned_short_1.selected.ip);
        assert_eq!(upstream_1[0]["port"], pinned_short_1.selected.port);
        assert_eq!(upstream_1[0]["placement"], "below_l1");

        let cnt_key_1 = format!(
            "omni:lb:sess_cnt:llm_prefill::{}:{}:0",
            pinned_short_1.selected.ip, pinned_short_1.selected.port
        );
        assert_eq!(
            entry_reg.get_kv(&cnt_key_1).as_deref(),
            Some("1"),
            "reverse feedback must commit short-prefill session affinity"
        );

        let rk2 = RequestKey::new("sess-fb-1", "gc-fb-2").unwrap();
        let out2 = omni_native_runtime::task::block_on(SecondaryDispatchPolicy::default().dispatch(
            RouteDispatchContext {
                cfg: &route_cfg,
                discovery: Some(&entry_reg),
                scheduling: Some(sched.clone()),
                session_id: rk2.session_id(),
                request_key: &rk2,
                total_tokens: 128,
                by_role: &empty_hits,
                affinity: None,
            },
        ))
        .unwrap();
        assert_eq!(out2.branch, "short");
        let chosen_short_2 = out2.selected_eval.as_ref().expect("selected_eval");
        assert_eq!(chosen_short_2.selected.ip, pinned_short_1.selected.ip);
        assert_eq!(chosen_short_2.selected.port, pinned_short_1.selected.port);
        assert_eq!(
            chosen_short_2.running_requests, 0,
            "Turn 1 strategy-only commit must not inflate short-prefill dispatch load"
        );

        let rk3 = RequestKey::new("sess-fb-2", "gc-fb-3").unwrap();
        let out3 = omni_native_runtime::task::block_on(SecondaryDispatchPolicy::default().dispatch(
            RouteDispatchContext {
                cfg: &route_cfg,
                discovery: Some(&entry_reg),
                scheduling: Some(sched.clone()),
                session_id: rk3.session_id(),
                request_key: &rk3,
                total_tokens: 2048,
                by_role: &empty_hits,
                affinity: None,
            },
        ))
        .unwrap();
        assert_eq!(out3.branch, "long");
        let upstream_3 = out3.role_subscriptions["llm_prefill_long"]["upstream"]
            .as_array()
            .expect("upstream array");
        assert_eq!(upstream_3.len(), 1);
        assert_ne!(
            upstream_3[0]["ip"], pinned_short_1.selected.ip,
            "second session should balance reverse feedback onto the other short-prefill replica"
        );

        let mut rr_entry_cfg = RegistryConfig::new("entry-rr", "127.0.0.1", 22010, 1, &url);
        rr_entry_cfg.query_interval = 0.0;
        rr_entry_cfg.scheduling.enabled = false;
        let rr_entry_reg = ServiceRegistry::new(rr_entry_cfg).unwrap();
        let rr_cfg = CacheRouteConfig {
            short_prefill_role: "llm_prefill".into(),
            long_prefill_role: Some("llm_prefill_long".into()),
            decode_role: "llm".into(),
            short_max_uncached_tokens: 512,
            primary_load_balance: Some(LoadBalanceSpec::RoundRobin),
            secondary_load_balance: Some(LoadBalanceSpec::RoundRobin),
            downstream_load_balance: Some(LoadBalanceSpec::RoundRobin),
            secondary_feedback_to_primary: Some(true),
            ..CacheRouteConfig::default()
        };
        let rk_rr1 = RequestKey::new("sess-rr-1", "gc-rr-1").unwrap();
        let out_rr1 = omni_native_runtime::task::block_on(SecondaryDispatchPolicy::default().dispatch(
            RouteDispatchContext {
                cfg: &rr_cfg,
                discovery: Some(&rr_entry_reg),
                scheduling: None,
                session_id: rk_rr1.session_id(),
                request_key: &rk_rr1,
                total_tokens: 2048,
                by_role: &empty_hits,
                affinity: None,
            },
        ))
        .unwrap();
        let rk_rr2 = RequestKey::new("sess-rr-2", "gc-rr-2").unwrap();
        let out_rr2 = omni_native_runtime::task::block_on(SecondaryDispatchPolicy::default().dispatch(
            RouteDispatchContext {
                cfg: &rr_cfg,
                discovery: Some(&rr_entry_reg),
                scheduling: None,
                session_id: rk_rr2.session_id(),
                request_key: &rk_rr2,
                total_tokens: 2048,
                by_role: &empty_hits,
                affinity: None,
            },
        ))
        .unwrap();
        assert_ne!(
            out_rr1.role_subscriptions["llm_prefill_long"]["upstream"][0]["ip"],
            out_rr2.role_subscriptions["llm_prefill_long"]["upstream"][0]["ip"],
            "RoundRobin short-prefill cursor must advance on reverse-feedback long requests"
        );

        short_0.stop().unwrap();
        short_1.stop().unwrap();
        let rk_down = RequestKey::new("sess-fb-down", "gc-fb-down").unwrap();
        let out_down = omni_native_runtime::task::block_on(SecondaryDispatchPolicy::default().dispatch(
            RouteDispatchContext {
                cfg: &route_cfg,
                discovery: Some(&entry_reg),
                scheduling: Some(sched),
                session_id: rk_down.session_id(),
                request_key: &rk_down,
                total_tokens: 2048,
                by_role: &empty_hits,
                affinity: None,
            },
        ))
        .unwrap();
        assert_eq!(out_down.branch, "long");
        assert_eq!(
            out_down.role_subscriptions["llm_prefill_long"]["upstream"],
            json!([])
        );
    }
}
