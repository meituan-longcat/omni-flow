//! Structured advisory telemetry. Admission/MM retain all resource ownership.
use super::{DiscoveryError, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefixAffinityMode {
    #[default]
    Auto,
    Off,
    On,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct PrefixAffinityConfig {
    pub mode: PrefixAffinityMode,
    pub ttl_seconds: u64,
    pub max_replicas_per_prefix: usize,
    pub probe_timeout_ms: u64,
    pub max_load_skew: usize,
    pub local_cache_ttl_ms: u64,
    pub write_throttle_ms: u64,
    pub local_cache_capacity: usize,
}

impl Default for PrefixAffinityConfig {
    fn default() -> Self {
        Self {
            mode: PrefixAffinityMode::Auto,
            ttl_seconds: crate::hyperparams::discovery::PREFIX_AFFINITY_TTL_S,
            max_replicas_per_prefix: crate::hyperparams::discovery::PREFIX_AFFINITY_MAX_REPLICAS,
            probe_timeout_ms: crate::hyperparams::discovery::PREFIX_AFFINITY_PROBE_TIMEOUT_MS,
            max_load_skew: crate::hyperparams::discovery::PREFIX_AFFINITY_MAX_LOAD_SKEW,
            local_cache_ttl_ms: crate::hyperparams::discovery::PREFIX_AFFINITY_LOCAL_CACHE_TTL_MS,
            write_throttle_ms: crate::hyperparams::discovery::PREFIX_AFFINITY_WRITE_THROTTLE_MS,
            local_cache_capacity: crate::hyperparams::discovery::PREFIX_AFFINITY_LOCAL_CACHE_CAPACITY,
        }
    }
}

impl PrefixAffinityConfig {
    pub fn validate(&self) -> Result<()> {
        if self.ttl_seconds == 0 || self.ttl_seconds > 86_400 * 7 {
            return Err(DiscoveryError::Invalid("invalid prefix_affinity.ttl_seconds".into()));
        }
        if self.max_replicas_per_prefix == 0 || self.max_replicas_per_prefix > 256 {
            return Err(DiscoveryError::Invalid("invalid prefix_affinity.max_replicas_per_prefix".into()));
        }
        if self.probe_timeout_ms == 0 || self.probe_timeout_ms > 10_000 {
            return Err(DiscoveryError::Invalid("invalid prefix_affinity.probe_timeout_ms".into()));
        }
        if self.local_cache_capacity == 0 || self.local_cache_capacity > 65_536 {
            return Err(DiscoveryError::Invalid("invalid prefix_affinity.local_cache_capacity".into()));
        }
        Ok(())
    }
}

#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]
#[serde(default,deny_unknown_fields)]
pub struct SchedulingConfig {
    pub enabled:bool,
    pub report_interval_ms:u64,
    pub session_ttl_seconds: u64,
    pub balance: BalancePolicyConfig,
    pub prefix_affinity: PrefixAffinityConfig,
    pub cache_affinity: CacheAffinityConfig,
    #[serde(default)]
    pub secondary_dispatch: SecondaryDispatchConfig,
    #[serde(default)]
    pub role_overrides: BTreeMap<String, RoleRoutingOverride>,
    #[serde(default)]
    pub interface_overrides: BTreeMap<String, RoleRoutingOverride>,
    #[serde(default)]
    pub branch_routing: serde_json::Value,
}

/// Generic secondary-dispatch parameters owned by ingress/routing nodes (e.g. Entry).
/// Controls when a request initially evaluated against a primary target role is
/// re-scheduled (secondary dispatch) to a secondary role and how downstream handoff
/// (e.g. Decode cache-aware evaluation & co-location transfer) behaves.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct SecondaryDispatchConfig {
    pub enabled: bool,
    /// Maximum uncached tokens allowed on the primary target before secondary dispatch.
    pub max_primary_uncached_tokens: usize,
    /// Optional hard uncached-token ceiling for warm cache-hit requests staying on the
    /// primary target. `None` defaults strictly to `max_primary_uncached_tokens` so
    /// high-hit ultra-long prompts with large uncached tails cannot stall short prefill.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warm_max_primary_uncached_tokens: Option<usize>,
    /// Minimum cache hit ratio on the primary target to keep the request on primary.
    pub min_primary_hit_ratio: f64,
    /// Maximum busy ratio on the primary target before overflowing to secondary role.
    pub max_primary_busy_ratio: f64,
    /// Whether to pin the evaluated candidate so the next hop reuses it without re-running selection.
    pub pin_evaluated_target: bool,
    /// Whether downstream consumer routing (e.g. Decode) is transferred to live evaluation at
    /// the chosen producer hop (true = producer re-evaluates downstream against live load on handoff;
    /// false = joint pre-evaluation pins both producer and downstream consumer up front so
    /// `GlobalParameters` pub/sub and staged preload bind the exact selected pair immediately).
    pub transfer_downstream_route_to_selected: bool,
    /// Optional extensible JSON rules (evaluated in order when non-empty).
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub rules: serde_json::Value,
}

impl Default for SecondaryDispatchConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_primary_uncached_tokens:
                crate::hyperparams::discovery::CACHE_SHORT_MAX_UNCACHED_TOKENS,
            warm_max_primary_uncached_tokens: None,
            min_primary_hit_ratio:
                crate::hyperparams::discovery::CACHE_WARM_HIT_RATIO_THRESHOLD,
            max_primary_busy_ratio: crate::hyperparams::observability::RESOURCE_BUSY_UTIL_THRESHOLD,
            pin_evaluated_target: true,
            transfer_downstream_route_to_selected: false,
            rules: serde_json::Value::Null,
        }
    }
}

impl SecondaryDispatchConfig {
    /// Effective hard uncached-token cap for warm primary cache hits.
    pub fn effective_warm_max_primary_uncached_tokens(&self) -> usize {
        self.warm_max_primary_uncached_tokens
            .unwrap_or(self.max_primary_uncached_tokens)
            .max(self.max_primary_uncached_tokens)
    }

    pub fn validate(&self) -> Result<()> {
        if !self.min_primary_hit_ratio.is_finite()
            || self.min_primary_hit_ratio < 0.0
            || self.min_primary_hit_ratio > 1.0
        {
            return Err(DiscoveryError::Invalid(
                "invalid secondary_dispatch.min_primary_hit_ratio".into(),
            ));
        }
        if !self.max_primary_busy_ratio.is_finite()
            || self.max_primary_busy_ratio <= 0.0
            || self.max_primary_busy_ratio > 10.0
        {
            return Err(DiscoveryError::Invalid(
                "invalid secondary_dispatch.max_primary_busy_ratio".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct RoleRoutingOverride {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strategy: Option<AffinityBalanceStrategy>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_load_skew: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_busy_ratio: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub affinity_weight: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_weight: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_tier_weight: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host_tier_weight: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefer_colocation: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub colocation_max_load_skew: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub colocation_bonus: Option<f64>,
}

impl RoleRoutingOverride {
    pub fn validate_under(&self, section: &str, key: &str) -> Result<()> {
        if let Some(ratio) = self.max_busy_ratio {
            if !ratio.is_finite() || ratio < 0.0 || ratio > 10.0 {
                return Err(DiscoveryError::Invalid(format!(
                    "invalid {section}.{key}.max_busy_ratio"
                )));
            }
        }
        for (name, val) in [
            ("affinity_weight", self.affinity_weight),
            ("load_weight", self.load_weight),
            ("device_tier_weight", self.device_tier_weight),
            ("host_tier_weight", self.host_tier_weight),
            ("colocation_bonus", self.colocation_bonus),
        ] {
            if let Some(v) = val {
                if !v.is_finite() || v < 0.0 || v > 100.0 {
                    return Err(DiscoveryError::Invalid(format!(
                        "invalid {section}.{key}.{name}"
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn validate(&self, role: &str) -> Result<()> {
        self.validate_under("role_overrides", role)
    }

    pub fn apply_to(&self, balance: &mut BalancePolicyConfig, skew: &mut usize, busy: &mut f64) {
        if let Some(strategy) = self.strategy { balance.strategy = strategy; }
        if let Some(weight) = self.affinity_weight { balance.affinity_weight = weight; }
        if let Some(weight) = self.load_weight { balance.load_weight = weight; }
        if let Some(weight) = self.device_tier_weight { balance.device_tier_weight = weight; }
        if let Some(weight) = self.host_tier_weight { balance.host_tier_weight = weight; }
        if let Some(prefer) = self.prefer_colocation { balance.prefer_colocation = prefer; }
        if let Some(coloc_skew) = self.colocation_max_load_skew { balance.colocation_max_load_skew = coloc_skew; }
        if let Some(bonus) = self.colocation_bonus { balance.colocation_bonus = bonus; }
        if let Some(max_skew) = self.max_load_skew { *skew = max_skew; }
        if let Some(max_busy) = self.max_busy_ratio { *busy = max_busy; }
    }
}

fn extract_interface_short_name<'a>(role: &str, interface: &'a str) -> &'a str {
    if interface.is_empty() {
        return "";
    }
    if let Some(rest) = interface.strip_prefix(role) {
        if let Some(name) = rest.strip_prefix(".interface.") {
            return name;
        }
        if let Some(name) = rest.strip_prefix(".graph_call.") {
            return name;
        }
        if let Some(name) = rest.strip_prefix('.') {
            return name;
        }
    }
    interface
}

impl SchedulingConfig {
    fn matching_interface_overrides<'a>(
        &'a self,
        role: &str,
        interface: &str,
    ) -> Vec<&'a RoleRoutingOverride> {
        if interface.is_empty() || self.interface_overrides.is_empty() {
            return Vec::new();
        }
        let short_name = extract_interface_short_name(role, interface);
        let mut keys = Vec::with_capacity(3);
        if !short_name.is_empty() {
            keys.push(format!("{role}.{short_name}"));
        }
        if !keys.iter().any(|existing| existing == interface) {
            keys.push(interface.to_owned());
        }
        if !short_name.is_empty() {
            let canonical = format!("{role}.interface.{short_name}");
            if !keys.iter().any(|existing| existing == &canonical) {
                keys.push(canonical);
            }
        }
        keys.into_iter()
            .filter_map(|key| self.interface_overrides.get(&key))
            .collect()
    }

    pub fn resolve_balance_for_role(&self, role: &str) -> (BalancePolicyConfig, usize, f64) {
        self.resolve_balance_for_interface(role, "")
    }

    pub fn resolve_balance_for_interface(&self, role: &str, interface: &str) -> (BalancePolicyConfig, usize, f64) {
        let mut balance = self.balance.clone();
        let mut skew = self.cache_affinity.max_load_skew;
        let mut busy = self.cache_affinity.max_busy_ratio;
        if let Some(role_override) = self.role_overrides.get(role) {
            role_override.apply_to(&mut balance, &mut skew, &mut busy);
        }
        for iface_override in self.matching_interface_overrides(role, interface) {
            iface_override.apply_to(&mut balance, &mut skew, &mut busy);
        }
        (balance, skew, busy)
    }

    pub fn has_explicit_max_load_skew_for_interface(&self, role: &str, interface: &str) -> bool {
        self.role_overrides
            .get(role)
            .and_then(|ov| ov.max_load_skew)
            .is_some()
            || self
                .matching_interface_overrides(role, interface)
                .into_iter()
                .any(|ov| ov.max_load_skew.is_some())
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AffinityBalanceStrategy {
    LoadOnly,
    LoadFirst,
    #[default]
    AffinityFirst,
    Weighted,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct BalancePolicyConfig {
    pub strategy: AffinityBalanceStrategy,
    pub affinity_weight: f64,
    pub load_weight: f64,
    pub device_tier_weight: f64,
    pub host_tier_weight: f64,
    pub prefer_colocation: bool,
    pub colocation_max_load_skew: usize,
    pub colocation_bonus: f64,
}

impl Default for BalancePolicyConfig {
    fn default() -> Self {
        Self {
            strategy: AffinityBalanceStrategy::AffinityFirst,
            affinity_weight: crate::hyperparams::discovery::BALANCE_AFFINITY_WEIGHT,
            load_weight: crate::hyperparams::discovery::BALANCE_LOAD_WEIGHT,
            device_tier_weight: crate::hyperparams::discovery::BALANCE_DEVICE_TIER_WEIGHT,
            host_tier_weight: crate::hyperparams::discovery::BALANCE_HOST_TIER_WEIGHT,
            prefer_colocation: true,
            colocation_max_load_skew: 0,
            colocation_bonus: crate::hyperparams::discovery::BALANCE_COLOCATION_BONUS,
        }
    }
}

impl BalancePolicyConfig {
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("balance.affinity_weight", self.affinity_weight),
            ("balance.load_weight", self.load_weight),
            ("balance.device_tier_weight", self.device_tier_weight),
            ("balance.host_tier_weight", self.host_tier_weight),
            ("balance.colocation_bonus", self.colocation_bonus),
        ] {
            if !val.is_finite() || val < 0.0 || val > 100.0 {
                return Err(DiscoveryError::Invalid(format!("invalid {name}")));
            }
        }
        if matches!(self.strategy, AffinityBalanceStrategy::Weighted)
            && self.affinity_weight == 0.0
            && self.load_weight == 0.0
        {
            return Err(DiscoveryError::Invalid(
                "balance.affinity_weight and balance.load_weight cannot both be 0 in weighted strategy".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct CacheAffinityConfig {
    pub enabled: bool,
    pub top_k: usize,
    pub probe_timeout_ms: u64,
    pub max_load_skew: usize,
    pub max_busy_ratio: f64,
    pub short_max_uncached_tokens: usize,
    pub warm_hit_ratio_threshold: f64,
    pub macro_page_tokens: usize,
    pub session_routing_enabled: bool,
}
impl Default for CacheAffinityConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            top_k: crate::hyperparams::discovery::CACHE_AFFINITY_TOP_K,
            probe_timeout_ms: crate::hyperparams::discovery::CACHE_AFFINITY_PROBE_TIMEOUT_MS,
            max_load_skew: crate::hyperparams::discovery::PREFIX_AFFINITY_MAX_LOAD_SKEW,
            max_busy_ratio: crate::hyperparams::observability::RESOURCE_BUSY_UTIL_THRESHOLD,
            short_max_uncached_tokens:
                crate::hyperparams::discovery::CACHE_SHORT_MAX_UNCACHED_TOKENS,
            warm_hit_ratio_threshold:
                crate::hyperparams::discovery::CACHE_WARM_HIT_RATIO_THRESHOLD,
            macro_page_tokens: 0,
            session_routing_enabled: true,
        }
    }
}
impl CacheAffinityConfig {
    pub fn validate(&self) -> Result<()> {
        if self.top_k == 0 || self.top_k > 64 {
            return Err(DiscoveryError::Invalid("invalid cache_affinity.top_k".into()));
        }
        if self.probe_timeout_ms == 0 || self.probe_timeout_ms > 10_000 {
            return Err(DiscoveryError::Invalid("invalid cache_affinity.probe_timeout_ms".into()));
        }
        if !self.max_busy_ratio.is_finite() || self.max_busy_ratio < 0.0 || self.max_busy_ratio > 10.0 {
            return Err(DiscoveryError::Invalid("invalid cache_affinity.max_busy_ratio".into()));
        }
        if !self.warm_hit_ratio_threshold.is_finite()
            || self.warm_hit_ratio_threshold < 0.0
            || self.warm_hit_ratio_threshold > 1.0
        {
            return Err(DiscoveryError::Invalid("invalid cache_affinity.warm_hit_ratio_threshold".into()));
        }
        Ok(())
    }
}

impl Default for SchedulingConfig {
    fn default()->Self {
        Self {
            enabled: true,
            report_interval_ms: crate::hyperparams::discovery::SCHEDULING_LOAD_REPORT_INTERVAL_MS,
            session_ttl_seconds: crate::hyperparams::discovery::SCHEDULING_DEFAULT_SESSION_TTL_S,
            balance: BalancePolicyConfig::default(),
            prefix_affinity: PrefixAffinityConfig::default(),
            cache_affinity: CacheAffinityConfig::default(),
            secondary_dispatch: SecondaryDispatchConfig::default(),
            role_overrides: BTreeMap::new(),
            interface_overrides: BTreeMap::new(),
            branch_routing: serde_json::Value::Null,
        }
    }
}
impl SchedulingConfig {
    pub fn validate(&self)->Result<()> {
        if self.report_interval_ms == 0
            || self.report_interval_ms > crate::hyperparams::discovery::SCHEDULING_LOAD_REPORT_MAX_INTERVAL_MS
        {
            return Err(DiscoveryError::Invalid("invalid load report interval".into()));
        }
        if self.session_ttl_seconds > 86_400 {
            return Err(DiscoveryError::Invalid("invalid session_ttl_seconds".into()));
        }
        self.balance.validate()?;
        self.prefix_affinity.validate()?;
        self.cache_affinity.validate()?;
        self.secondary_dispatch.validate()?;
        for (role, ov) in &self.role_overrides {
            if role.is_empty() {
                return Err(DiscoveryError::Invalid("role_overrides key cannot be empty".into()));
            }
            ov.validate(role)?;
        }
        for (iface_key, ov) in &self.interface_overrides {
            if iface_key.is_empty() {
                return Err(DiscoveryError::Invalid("interface_overrides key cannot be empty".into()));
            }
            ov.validate_under("interface_overrides", iface_key)?;
        }
        Ok(())
    }
}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DpLoad {
    pub running_requests:usize,
    /// Physical pool IDs retain capacity units, resource kinds and location.
    #[serde(default)] pub resources:serde_json::Value,
}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LoadReport {
    pub sequence:u64,
    pub sampled_at:f64,
    /// Instance-wide admission count/limit; do not divide or replicate as a DP limit.
    pub running_requests:usize,
    pub max_running_requests:i64,
    #[serde(default)]
    pub queued_requests:usize,
    #[serde(default)]
    pub waiting_downstream:usize,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metrics: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub interface_metrics: BTreeMap<String, BTreeMap<String, f64>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub interface_digests: BTreeMap<String, BTreeMap<String, super::metrics::MetricDigest>>,
    pub dp:BTreeMap<String,DpLoad>,
}
impl LoadReport {
    pub fn validate(&self,dp_size:i64)->Result<()> {
        if !self.sampled_at.is_finite() || self.sampled_at<0.0 {return Err(DiscoveryError::Invalid("invalid load sample time".into()));}
        if dp_size<1 || self.dp.len()!=dp_size as usize {return Err(DiscoveryError::Invalid("load report must cover every DP".into()));}
        for dp in self.dp.keys() {
            let index=dp.parse::<i64>().map_err(|_|DiscoveryError::Invalid("invalid load DP".into()))?;
            if index<0 || index>=dp_size || index.to_string()!=*dp {return Err(DiscoveryError::Invalid("invalid load DP identity".into()));}
        }
        Ok(())
    }
}
#[derive(Default)]
pub struct DispatchLoad {
    tick:u64,
    samples:BTreeMap<(String,String,i64),(u64,usize)>,
    uncached_samples:BTreeMap<(String,String,i64),(u64,usize)>,
    reservation_owner:std::sync::Arc<()>,
    next_reservation:u64,
    reservations:BTreeMap<u64,(String,String,i64)>,
    inflight:BTreeMap<(String,String,i64),usize>,
}
/// Advisory scheduling prediction, not an admission or MM resource lease.
/// The native IO owner must consume this token with commit/release after the
/// operation's physical completion, including cancellation and failure. Dropping
/// an observer is not evidence that a submitted assignment did not execute.
#[derive(Debug)]
pub struct DispatchReservation {
    owner:std::sync::Arc<()>,
    id:u64,
}
impl DispatchLoad {
    pub fn tick(&mut self)->u64 {let value=self.tick;self.tick=self.tick.wrapping_add(1);value}
    pub fn pending(&mut self,instance:&str,boot:&str,dp:i64,sequence:u64)->usize {
        let key=(instance.into(),boot.into(),dp);
        let entry=self.samples.entry(key.clone()).or_insert((sequence,0));
        if sequence>entry.0 {*entry=(sequence,0);}
        entry.1.saturating_add(self.inflight.get(&key).copied().unwrap_or(0))
    }
    pub fn pending_uncached(&mut self,instance:&str,boot:&str,dp:i64,sequence:u64)->usize {
        let key=(instance.into(),boot.into(),dp);
        let entry=self.uncached_samples.entry(key).or_insert((sequence,0));
        if sequence>entry.0 {*entry=(sequence,0);}
        entry.1
    }
    pub fn note_dispatch(&mut self,instance:&str,boot:&str,dp:i64) {
        let entry=self.samples.entry((instance.into(),boot.into(),dp)).or_default();
        entry.1=entry.1.saturating_add(1);
    }
    pub fn note_dispatch_with_uncached(&mut self,instance:&str,boot:&str,dp:i64,uncached_tokens:usize) {
        self.note_dispatch(instance,boot,dp);
        if uncached_tokens > 0 {
            let entry=self.uncached_samples.entry((instance.into(),boot.into(),dp)).or_default();
            entry.1=entry.1.saturating_add(uncached_tokens);
        }
    }
    /// Reserve under the same short lock as snapshot/policy selection, before
    /// awaiting assignment. A newer telemetry sample cannot erase this count.
    pub fn reserve(&mut self,instance:&str,boot:&str,dp:i64)->Result<DispatchReservation> {
        let next=self.next_reservation.checked_add(1)
            .ok_or_else(||DiscoveryError::Invalid("dispatch reservation identifiers exhausted".into()))?;
        let key=(instance.into(),boot.into(),dp);
        let count=self.inflight.get(&key).copied().unwrap_or(0).checked_add(1)
            .ok_or_else(||DiscoveryError::Invalid("dispatch reservation count exhausted".into()))?;
        let id=self.next_reservation;
        self.next_reservation=next;
        self.inflight.insert(key.clone(),count);
        self.reservations.insert(id,key);
        Ok(DispatchReservation {owner:self.reservation_owner.clone(),id})
    }
    fn remove_reservation(&mut self,reservation:DispatchReservation)->bool {
        if !std::sync::Arc::ptr_eq(&self.reservation_owner,&reservation.owner) {return false;}
        let Some(key)=self.reservations.remove(&reservation.id) else {return false;};
        if let Some(count)=self.inflight.get_mut(&key) {
            if *count>1 {*count-=1;} else {self.inflight.remove(&key);}
        }
        true
    }
    /// Replace this prediction with exactly one dispatch to the actual Lua
    /// winner, which may differ from the policy's preferred DP or incarnation.
    /// Returns false for a token belonging to a different estimator.
    pub fn commit(&mut self,reservation:DispatchReservation,instance:&str,boot:&str,dp:i64)->bool {
        if !self.remove_reservation(reservation) {return false;}
        self.note_dispatch(instance,boot,dp);
        true
    }
    /// Failure releases only this operation's prediction, never another token.
    pub fn release(&mut self,reservation:DispatchReservation)->bool {self.remove_reservation(reservation)}
    // In-flight owners outlive roster changes and still have to settle their
    // tokens. Only completed dispatch estimates are pruned by discovery.
    pub fn retain(&mut self,live:&std::collections::BTreeSet<(String,String,i64)>) {
        self.samples.retain(|key,_|live.contains(key));
        self.uncached_samples.retain(|key,_|live.contains(key));
    }
}
#[derive(Clone,Debug,Serialize,Deserialize,Default)]
#[serde(rename_all="snake_case")]
pub enum LoadSource {#[default] Auto,Requests,Slots}
#[derive(Clone,Debug,Serialize,Deserialize,Default)]
#[serde(default,deny_unknown_fields)]
pub struct ReportingConfig {
    pub source:LoadSource,
}
impl ReportingConfig {
    pub fn report(&self,sequence:u64,sampled_at:f64,running_by_dp:&[usize],limit:i64,dp_size:i64,resources:&serde_json::Value)->Result<LoadReport> {
        if dp_size<1 || running_by_dp.len()!=dp_size as usize {return Err(DiscoveryError::Invalid("request counts must cover every DP".into()));}
        let mut dp=BTreeMap::new();
        for (index,&running_requests) in running_by_dp.iter().enumerate() {
            let pools=resources["dp"][index.to_string()]["pools"].as_object();
            if matches!(self.source,LoadSource::Slots) && pools.is_none_or(|p|p.is_empty()) {
                return Err(DiscoveryError::Invalid(format!("missing capacity report for DP {index}")));
            }
            dp.insert(index.to_string(),DpLoad {running_requests,resources:serde_json::Value::Object(pools.cloned().unwrap_or_default())});
        }
        let report=LoadReport {
            sequence,
            sampled_at,
            running_requests:running_by_dp.iter().sum(),
            max_running_requests:limit,
            queued_requests:0,
            waiting_downstream:0,
            metrics:BTreeMap::new(),
            interface_metrics:BTreeMap::new(),
            interface_digests:BTreeMap::new(),
            dp,
        };
        report.validate(dp_size)?;Ok(report)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn dispatch_count_is_per_incarnation_dp_and_sample() {
        let mut cache=DispatchLoad::default();assert_eq!(cache.pending("i","b",0,1),0);
        cache.note_dispatch("i","b",0);assert_eq!(cache.pending("i","b",0,1),1);
        assert_eq!(cache.pending("i","b",1,1),0);assert_eq!(cache.pending("i","new",0,1),0);
        assert_eq!(cache.pending("i","b",0,2),0);
    }
    #[test] fn newer_samples_reset_dispatches_but_preserve_inflight_reservations() {
        let mut cache=DispatchLoad::default();
        cache.pending("i","b",0,1);
        cache.note_dispatch("i","b",0);
        let token=cache.reserve("i","b",0).unwrap();
        assert_eq!(cache.pending("i","b",0,1),2);
        assert_eq!(cache.pending("i","b",0,2),1);
        assert_eq!(cache.pending("i","b",0,1),1,"older samples cannot reset state");
        assert!(cache.commit(token,"i","b",0));
        assert_eq!(cache.pending("i","b",0,2),1,"commit replaces rather than doubles the reservation");
        assert_eq!(cache.pending("i","b",0,3),0);
    }
    #[test] fn commit_moves_only_its_prediction_to_the_actual_winner() {
        let mut cache=DispatchLoad::default();
        cache.pending("i","b",0,1);cache.pending("other","new",1,1);
        let first=cache.reserve("i","b",0).unwrap();
        let second=cache.reserve("i","b",0).unwrap();
        assert!(cache.commit(first,"other","new",1));
        assert_eq!(cache.pending("i","b",0,1),1);
        assert_eq!(cache.pending("other","new",1,1),1);
        assert!(cache.release(second));
        assert_eq!(cache.pending("i","b",0,1),0);
        assert_eq!(cache.pending("other","new",1,1),1);
        assert!(cache.reservations.is_empty());assert!(cache.inflight.is_empty());
    }
    #[test] fn release_is_isolated_by_token_incarnation_and_estimator() {
        let mut cache=DispatchLoad::default();
        let first=cache.reserve("i","old",0).unwrap();
        let second=cache.reserve("i","old",0).unwrap();
        let replacement=cache.reserve("i","new",0).unwrap();
        let mut other=DispatchLoad::default();
        let foreign=other.reserve("i","old",0).unwrap();
        assert!(!cache.release(foreign));
        assert_eq!(cache.pending("i","old",0,1),2);
        assert!(cache.release(first));
        assert_eq!(cache.pending("i","old",0,1),1);
        assert_eq!(cache.pending("i","new",0,1),1);
        assert!(cache.release(second));assert!(cache.release(replacement));
        assert_eq!(cache.pending("i","old",0,1),0);
        assert_eq!(cache.pending("i","new",0,1),0);
    }
    #[test] fn roster_pruning_keeps_inflight_owners_until_they_settle() {
        let mut cache=DispatchLoad::default();
        let token=cache.reserve("i","old",0).unwrap();
        cache.retain(&Default::default());
        assert_eq!(cache.pending("i","old",0,2),1);
        assert!(cache.commit(token,"i","new",0));
        assert_eq!(cache.pending("i","old",0,2),0);
        assert_eq!(cache.pending("i","new",0,0),1);
        assert!(cache.reservations.is_empty());assert!(cache.inflight.is_empty());
    }
    #[test] fn reservation_identifier_exhaustion_does_not_change_predictions() {
        let mut cache=DispatchLoad::default();cache.next_reservation=u64::MAX;
        assert!(cache.reserve("i","b",0).is_err());
        assert_eq!(cache.pending("i","b",0,1),0);
        assert!(cache.reservations.is_empty());assert!(cache.inflight.is_empty());
    }
    #[test] fn reports_preserve_dp_request_skew_and_raw_pool_capacity() {
        let config=ReportingConfig::default();
        let resources=serde_json::json!({"dp":{"0":{"pools":{"a":{"load":{"capacity":100,"available":30}}}},"1":{"pools":{"b":{"load":{"capacity":40,"available":7}}}}}});
        let report=config.report(1,1.0,&[2,7],10,2,&resources).unwrap();
        assert_eq!(report.dp["0"].running_requests,2);assert_eq!(report.dp["1"].running_requests,7);
        assert_eq!(report.dp["1"].resources["b"]["load"]["available"],7);
        let strict=ReportingConfig {source:LoadSource::Slots,..Default::default()};
        assert!(strict.report(1,1.0,&[0,0],10,2,&serde_json::Value::Null).is_err());
    }
    #[test]
    fn interface_overrides_layer_over_role_and_global_defaults() {
        let mut cfg = SchedulingConfig::default();
        cfg.balance.strategy = AffinityBalanceStrategy::AffinityFirst;
        cfg.cache_affinity.max_load_skew = 2;
        cfg.cache_affinity.max_busy_ratio = 0.85;
        cfg.role_overrides.insert(
            "vision_encoder".into(),
            RoleRoutingOverride {
                strategy: Some(AffinityBalanceStrategy::Weighted),
                affinity_weight: Some(0.6),
                max_busy_ratio: Some(0.9),
                ..RoleRoutingOverride::default()
            },
        );
        cfg.interface_overrides.insert(
            "vision_encoder.interface.encode".into(),
            RoleRoutingOverride {
                strategy: Some(AffinityBalanceStrategy::LoadOnly),
                max_load_skew: Some(5),
                ..RoleRoutingOverride::default()
            },
        );
        let (meta_bal, meta_skew, meta_busy) =
            cfg.resolve_balance_for_interface("vision_encoder", "vision_encoder.interface.inspect_meta");
        assert_eq!(meta_bal.strategy, AffinityBalanceStrategy::Weighted);
        assert!((meta_bal.affinity_weight - 0.6).abs() < 1e-6);
        assert_eq!(meta_skew, 2);
        assert!((meta_busy - 0.9).abs() < 1e-6);
        assert!(!cfg.has_explicit_max_load_skew_for_interface("vision_encoder", "inspect_meta"));

        let (enc_bal, enc_skew, enc_busy) =
            cfg.resolve_balance_for_interface("vision_encoder", "encode");
        assert_eq!(enc_bal.strategy, AffinityBalanceStrategy::LoadOnly);
        assert!((enc_bal.affinity_weight - 0.6).abs() < 1e-6);
        assert_eq!(enc_skew, 5);
        assert!((enc_busy - 0.9).abs() < 1e-6);
        assert!(cfg.has_explicit_max_load_skew_for_interface("vision_encoder", "vision_encoder.interface.encode"));
    }
}
