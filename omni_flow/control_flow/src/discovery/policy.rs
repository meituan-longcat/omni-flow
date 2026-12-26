//! Pure downstream-declared Rust policy, executed by the upstream router.
//! Snapshot and result contain data only; the framework owns all bindings.
use super::{
    load::{AffinityBalanceStrategy, BalancePolicyConfig, LoadReport},
    utils::{RoleMeta, RoleRouteCandidate},
    DiscoveryError, Result,
};
use serde::{Deserialize, Serialize};

pub type LoadBalance = fn(&LoadBalanceMeta) -> Result<LoadBalanceDecision>;
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateLoad {
    pub target:RoleRouteCandidate,
    pub instance_index:usize,
    pub pending_dispatches:usize,
    /// Pending uncached tokens from recent local dispatches between load-report ticks.
    #[serde(default)]
    pub pending_uncached_tokens: usize,
    #[serde(default)]
    pub prefix_affinity_score: f64,
    /// Matched continuous prefix tokens from Data Flow Top-K cache affinity (0 if not in Top-K).
    #[serde(default)]
    pub cache_matched_tokens: usize,
    /// Matched prefix tokens resident in Device(GPU) tier.
    #[serde(default)]
    pub cache_device_tokens: usize,
    /// Matched prefix tokens resident in Host RAM tier.
    #[serde(default)]
    pub cache_host_tokens: usize,
    /// Remaining uncached tokens (`total_tokens - cache_matched_tokens`).
    #[serde(default)]
    pub cache_uncached_tokens: usize,
    /// Optional co-location flag (e.g. Decode on same host IP as chosen Prefill).
    #[serde(default)]
    pub co_located_with_upstream: bool,
}
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoadBalanceMeta {
    pub role:String,
    pub interface:String,
    pub request:Option<crate::protocol::RequestKey>,
    pub session_id:String,
    /// One report per instance, containing all of that instance's DP records.
    pub instances:Vec<RoleMeta>,
    pub candidates:Vec<CandidateLoad>,
    pub now:f64,
    pub max_age_s:f64,
    pub selection_tick:u64,
    pub selection_ordinal:usize,
    pub requested_count:i64,
    #[serde(default)]
    pub prefix_max_load_skew: usize,
    #[serde(default = "default_cache_max_busy_ratio")]
    pub cache_max_busy_ratio: f64,
    #[serde(default)]
    pub balance: BalancePolicyConfig,
}
fn default_cache_max_busy_ratio() -> f64 {
    crate::hyperparams::observability::RESOURCE_BUSY_UTIL_THRESHOLD
}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoadBalanceDecision {pub target:RoleRouteCandidate}

/// Generic parameter descriptor exposed by a load-balance or route policy so
/// callers (CLI, API, WebUI) render and validate controls from policy metadata
/// rather than hardcoding policy-specific fields.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PolicyParamSpec {
    pub key: String,
    pub scope: String,
    pub label: String,
    pub value: f64,
    pub min: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exclusive_min: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    pub step: f64,
    pub integer: bool,
}

pub fn load_balance_tunable_params(
    is_local_only: bool,
    has_branch_routing: bool,
    current_max_busy: f64,
    sec_uncached: usize,
    sec_hit_ratio: f64,
    sec_busy_ratio: f64,
) -> Vec<PolicyParamSpec> {
    if is_local_only && !has_branch_routing {
        return Vec::new();
    }
    if has_branch_routing {
        return vec![
            PolicyParamSpec {
                key: "max_primary_uncached_tokens".into(),
                scope: "secondary_dispatch".into(),
                label: "主路未命中阈值 (tokens)".into(),
                value: sec_uncached as f64,
                min: 0.0,
                exclusive_min: None,
                max: None,
                step: 64.0,
                integer: true,
            },
            PolicyParamSpec {
                key: "min_primary_hit_ratio".into(),
                scope: "secondary_dispatch".into(),
                label: "主路热命中比阈值".into(),
                value: sec_hit_ratio,
                min: 0.0,
                exclusive_min: None,
                max: Some(1.0),
                step: 0.05,
                integer: false,
            },
            PolicyParamSpec {
                key: "max_primary_busy_ratio".into(),
                scope: "secondary_dispatch".into(),
                label: "主路繁忙溢出阈值".into(),
                value: sec_busy_ratio,
                min: 0.05,
                exclusive_min: Some(0.0),
                max: Some(10.0),
                step: 0.05,
                integer: false,
            },
        ];
    }
    vec![PolicyParamSpec {
        key: "max_busy_ratio".into(),
        scope: "interface_override".into(),
        label: "过载系数 (0=纯均衡 / ≤1满载前 / >1排队倍率)".into(),
        value: current_max_busy,
        min: 0.0,
        exclusive_min: None,
        max: Some(10.0),
        step: 0.05,
        integer: false,
    }]
}
impl LoadBalanceMeta {
    pub fn report(&self,candidate:&CandidateLoad)->Option<&LoadReport> {
        self.instances.get(candidate.instance_index)?.load.as_ref()
    }
    pub fn validate_decision(&self,decision:&LoadBalanceDecision)->Result<usize> {
        self.candidates.iter().position(|c|c.target==decision.target)
            .ok_or_else(||DiscoveryError::Invalid("_interface_loadbalance returned a target outside the candidate snapshot".into()))
    }
}
fn dp_entry<'a>(candidate: &CandidateLoad, meta: &'a LoadBalanceMeta) -> Option<&'a super::load::DpLoad> {
    let report = meta.report(candidate)?;
    let dp_idx = candidate.target.dp_idx;
    if (0..=15).contains(&dp_idx) {
        const SMALL_DP: [&str; 16] = [
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15",
        ];
        return report.dp.get(SMALL_DP[dp_idx as usize]);
    }
    report.dp.get(&dp_idx.to_string())
}
fn request_load(candidate: &CandidateLoad, meta: &LoadBalanceMeta) -> usize {
    let dp_running = dp_entry(candidate, meta).map_or(0, |dp| dp.running_requests);
    let dp_queued = meta.report(candidate).map_or(0, |report| {
        let dp_count = report.dp.len().max(1);
        if dp_count > 1 {
            report.queued_requests.div_ceil(dp_count)
        } else {
            report.queued_requests
        }
    });
    dp_running
        .saturating_add(dp_queued)
        .saturating_add(candidate.pending_dispatches)
}
fn fresh(candidate:&CandidateLoad,meta:&LoadBalanceMeta)->bool {
    // Allow small bounded NTP clock skew across physical hosts (consistent with
    // RoleMeta::is_healthy's `(now - stamp).abs() <= timeout`), while still
    // rejecting stale or non-finite samples.
    meta.report(candidate)
        .is_some_and(|r| r.sampled_at.is_finite() && (meta.now - r.sampled_at).abs() <= meta.max_age_s)
}
fn kv_available(candidate:&CandidateLoad,meta:&LoadBalanceMeta)->Option<f64> {
    let resources=dp_entry(candidate, meta)?.resources.as_object()?;
    let kv_rows: Vec<&serde_json::Value> = resources
        .values()
        .filter(|row| row["kinds"].as_array().is_some_and(|kinds| kinds.iter().any(|k| k == "kv")))
        .collect();
    if kv_rows.is_empty() {
        return None;
    }
    let ratio = |row: &serde_json::Value| -> f64 {
        let capacity = row["load"]["capacity"].as_u64().unwrap_or(0);
        let available = row["load"]["effective_available"]
            .as_u64()
            .or_else(|| row["load"]["available"].as_u64())
            .unwrap_or(0)
            .min(capacity);
        if capacity == 0 {
            0.0
        } else {
            available as f64 / capacity as f64
        }
    };
    // Prefer primary Device (L1) KV pools when declared so full cold Host/SSD
    // cache tiers never falsely mark a GPU instance as KV-exhausted.
    let device_min = kv_rows
        .iter()
        .copied()
        .filter(|row| row["location"]["storage"].get("device").is_some())
        .map(ratio)
        .reduce(f64::min);
    device_min.or_else(|| kv_rows.into_iter().map(ratio).reduce(f64::min))
}
fn choose_load_first_with_prefix_affinity(
    meta: &LoadBalanceMeta,
    capacity: bool,
) -> Option<LoadBalanceDecision> {
    if matches!(meta.balance.strategy, AffinityBalanceStrategy::LoadOnly) {
        return None;
    }
    if !meta.candidates.iter().any(|c| c.prefix_affinity_score > 0.0) {
        return None;
    }
    let start = (meta.selection_tick % meta.candidates.len() as u64) as usize;
    let metrics: smallvec::SmallVec<[(bool, usize, Option<f64>, f64); 16]> = meta
        .candidates
        .iter()
        .map(|candidate| {
            (
                fresh(candidate, meta),
                request_load(candidate, meta),
                if capacity { kv_available(candidate, meta) } else { None },
                candidate.prefix_affinity_score,
            )
        })
        .collect();
    let min_load = metrics
        .iter()
        .filter(|(is_fresh, _, kv, _)| *is_fresh && (!capacity || kv.is_none_or(|v| v > 0.0)))
        .map(|(_, load, _, _)| *load)
        .min()?;
    let max_allowed = min_load.saturating_add(meta.prefix_max_load_skew);
    let max_busy = meta.cache_max_busy_ratio;
    if matches!(meta.balance.strategy, AffinityBalanceStrategy::Weighted) {
        let max_load = metrics
            .iter()
            .filter(|(is_fresh, _, kv, _)| *is_fresh && (!capacity || kv.is_none_or(|v| v > 0.0)))
            .map(|(_, load, _, _)| *load)
            .max()
            .unwrap_or(min_load);
        let load_span = max_load.saturating_sub(min_load).max(1) as f64;
        let max_prefix_score = metrics
            .iter()
            .enumerate()
            .filter(|(idx, (af, ar, av, ascore))| {
                *af
                    && (!capacity || !av.is_some_and(|v| v <= 0.0))
                    && *ar <= max_allowed
                    && !(capacity && max_busy > 0.0 && exceeds_busy_guard(&meta.candidates[*idx], meta, max_busy))
                    && *ascore > 0.0
            })
            .map(|(_, (_, _, _, ascore))| *ascore)
            .fold(0.0f64, f64::max);
        if max_prefix_score <= 0.0 {
            return None;
        }
        let weight_sum = meta.balance.affinity_weight + meta.balance.load_weight;
        let (aff_w, load_w) = if weight_sum > 0.0 {
            (
                meta.balance.affinity_weight / weight_sum,
                meta.balance.load_weight / weight_sum,
            )
        } else {
            (0.0, 0.0)
        };
        let mut best: Option<(usize, f64)> = None;
        for offset in 0..meta.candidates.len() {
            let index = (start + offset) % meta.candidates.len();
            let (af, ar, av, ascore) = metrics[index];
            if !af
                || (capacity && av.is_some_and(|v| v <= 0.0))
                || ar > max_allowed
                || (capacity && max_busy > 0.0 && exceeds_busy_guard(&meta.candidates[index], meta, max_busy))
                || ascore <= 0.0
            {
                continue;
            }
            let aff_norm = (ascore / max_prefix_score).clamp(0.0, 1.0);
            let rel_load_norm = 1.0 - (((ar.saturating_sub(min_load)) as f64) / load_span);
            let has_capacity_limit = av.is_some()
                || meta
                    .report(&meta.candidates[index])
                    .is_some_and(|r| r.max_running_requests > 0);
            let load_norm = if has_capacity_limit {
                let abusy = busy_ratio(&meta.candidates[index], meta);
                rel_load_norm * (1.0 - abusy.clamp(0.0, 1.0))
            } else {
                rel_load_norm
            };
            let score = aff_w * aff_norm + load_w * load_norm;
            match best {
                None => best = Some((index, score)),
                Some((best_idx, best_score)) => {
                    let (_, br, bv, bscore) = metrics[best_idx];
                    let mut order = best_score.total_cmp(&score);
                    if order.is_eq() {
                        order = ar.cmp(&br);
                    }
                    if order.is_eq() {
                        order = bscore.total_cmp(&ascore);
                    }
                    if order.is_eq() && capacity {
                        order = bv.unwrap_or(0.0).total_cmp(&av.unwrap_or(0.0));
                    }
                    if order.is_lt() {
                        best = Some((index, score));
                    }
                }
            }
        }
        return best.map(|(index, _)| LoadBalanceDecision {
            target: meta.candidates[index].target.clone(),
        });
    }
    let mut best: Option<usize> = None;
    for offset in 0..meta.candidates.len() {
        let index = (start + offset) % meta.candidates.len();
        let (af, ar, av, ascore) = metrics[index];
        if !af
            || (capacity && av.is_some_and(|v| v <= 0.0))
            || ar > max_allowed
            || (capacity && max_busy > 0.0 && exceeds_busy_guard(&meta.candidates[index], meta, max_busy))
            || ascore <= 0.0
        {
            continue;
        }
        let Some(best_idx) = best else {
            best = Some(index);
            continue;
        };
        let (_, br, bv, bscore) = metrics[best_idx];
        let mut order = match meta.balance.strategy {
            AffinityBalanceStrategy::AffinityFirst => {
                let mut o = bscore.total_cmp(&ascore);
                if o.is_eq() {
                    o = ar.cmp(&br);
                }
                if o.is_eq() && capacity {
                    o = bv.unwrap_or(0.0).total_cmp(&av.unwrap_or(0.0));
                }
                o
            }
            AffinityBalanceStrategy::LoadFirst | AffinityBalanceStrategy::Weighted | AffinityBalanceStrategy::LoadOnly => {
                let mut o = ar.cmp(&br);
                if o.is_eq() {
                    o = bscore.total_cmp(&ascore);
                }
                if o.is_eq() && capacity {
                    o = bv.unwrap_or(0.0).total_cmp(&av.unwrap_or(0.0));
                }
                o
            }
        };
        if order.is_eq() && capacity {
            order = bv.unwrap_or(0.0).total_cmp(&av.unwrap_or(0.0));
        }
        if order.is_lt() {
            best = Some(index);
        }
    }
    best.map(|index| LoadBalanceDecision {
        target: meta.candidates[index].target.clone(),
    })
}

fn choose(meta:&LoadBalanceMeta,capacity:bool)->Result<LoadBalanceDecision> {
    if meta.candidates.is_empty() {return Err(DiscoveryError::Invalid("load balance has no candidates".into()));}
    let start=(meta.selection_tick%meta.candidates.len() as u64) as usize;
    let metrics: smallvec::SmallVec<[(bool, usize, Option<f64>, usize); 16]> = meta.candidates.iter().map(|candidate|(
        fresh(candidate,meta),request_load(candidate,meta),
        if capacity {kv_available(candidate,meta)} else {None},candidate.pending_dispatches)).collect();
    let mut best=start;
    for offset in 1..meta.candidates.len() {
        let index=(start+offset)%meta.candidates.len();
        let (af,ar,av,ap)=metrics[index];let (bf,br,bv,bp)=metrics[best];
        let mut order=bf.cmp(&af);
        if order.is_eq() && af {
            if capacity {order=bv.is_some_and(|v|v>0.0).cmp(&av.is_some_and(|v|v>0.0));}
            if order.is_eq() {order=ar.cmp(&br);}
            if order.is_eq() && capacity {order=bv.unwrap_or(0.0).total_cmp(&av.unwrap_or(0.0));}
        } else if order.is_eq() {order=ap.cmp(&bp);}
        if order.is_lt() {best=index;}
    }
    Ok(LoadBalanceDecision {target:meta.candidates[best].target.clone()})
}
/// Diffusion and other request-bound services.
pub fn requests(meta:&LoadBalanceMeta)->Result<LoadBalanceDecision> {choose(meta,false)}
/// LLM/paged-state services avoid exhausted KV, then compare DP request counts
/// and remaining physical capacity. These metrics are never summed into a score.
pub fn requests_and_kv(meta:&LoadBalanceMeta)->Result<LoadBalanceDecision> {choose(meta,true)}
/// Load-first cache-aware policy: prefer healthy candidates with available KV
/// that recently served the same explicit system prompt within `prefix_max_load_skew`,
/// falling back cleanly to `requests_and_kv`.
pub fn requests_kv_prefix_affinity(meta: &LoadBalanceMeta) -> Result<LoadBalanceDecision> {
    requests_kv_cache_aware(meta)
}
pub(crate) fn kv_utilization(candidate: &CandidateLoad, meta: &LoadBalanceMeta) -> f64 {
    kv_available(candidate, meta)
        .map(|avail| (1.0 - avail).clamp(0.0, 1.0))
        .unwrap_or(0.0)
}
pub(crate) fn inflight_uncached_tokens(candidate: &CandidateLoad, meta: &LoadBalanceMeta) -> usize {
    let reported = meta.report(candidate).map_or(0, |report| {
        let key = omni_native_runtime::limits::INFLIGHT_UNCACHED_TOKENS_METRIC;
        let raw = report
            .interface_metrics
            .get(&meta.interface)
            .and_then(|bucket| bucket.get(key))
            .copied()
            .or_else(|| {
                let short = meta.interface.rsplit('.').next().unwrap_or("");
                (!short.is_empty())
                    .then(|| report.interface_metrics.get(short).and_then(|b| b.get(key)).copied())
                    .flatten()
            })
            .or_else(|| report.metrics.get(key).copied())
            .or_else(|| {
                report
                    .interface_metrics
                    .values()
                    .filter_map(|bucket| bucket.get(key).copied())
                    .find(|v| v.is_finite() && *v > 0.0)
            })
            .unwrap_or(0.0);
        if raw.is_finite() && raw > 0.0 {
            raw.round() as usize
        } else {
            0
        }
    });
    reported.saturating_add(candidate.pending_uncached_tokens)
}
fn busy_ratio(candidate: &CandidateLoad, meta: &LoadBalanceMeta) -> f64 {
    let kv_busy = kv_utilization(candidate, meta);
    let Some(report) = meta.report(candidate) else {
        return kv_busy;
    };
    let req_busy = if report.max_running_requests > 0 {
        let dp_running = dp_entry(candidate, meta)
            .map_or(0, |dp| dp.running_requests)
            .saturating_add(candidate.pending_dispatches);
        let base_running = if report.dp.len() > 1 {
            report
                .running_requests
                .saturating_add(candidate.pending_dispatches)
                .max(dp_running)
        } else {
            dp_running
        };
        let effective = base_running.saturating_add(report.queued_requests);
        (effective as f64) / (report.max_running_requests as f64)
    } else {
        0.0
    };
    req_busy.max(kv_busy)
}

fn weighted_cache_affinity(meta: &LoadBalanceMeta, candidate: &CandidateLoad) -> f64 {
    let matched = candidate.cache_matched_tokens;
    let dev = candidate.cache_device_tokens;
    let host = candidate.cache_host_tokens;
    let other = matched.saturating_sub(dev.saturating_add(host));
    let other_w = meta.balance.host_tier_weight * 0.5;
    (dev as f64) * meta.balance.device_tier_weight
        + (host as f64) * meta.balance.host_tier_weight
        + (other as f64) * other_w
}

pub(crate) fn exceeds_busy_guard(candidate: &CandidateLoad, meta: &LoadBalanceMeta, max_busy: f64) -> bool {
    if max_busy <= 0.0 {
        return true;
    }
    let kv_busy = kv_utilization(candidate, meta);
    let kv_limit = max_busy.min(0.95);
    if kv_busy > kv_limit {
        return true;
    }
    busy_ratio(candidate, meta) > max_busy
}

pub(crate) fn session_binding_should_migrate(
    candidate: &CandidateLoad,
    meta: &LoadBalanceMeta,
) -> bool {
    if matches!(meta.balance.strategy, AffinityBalanceStrategy::LoadOnly)
        || meta.cache_max_busy_ratio <= 0.0
    {
        return true;
    }
    if !fresh(candidate, meta) {
        return false;
    }
    if kv_available(candidate, meta).is_some_and(|avail| avail <= 0.0) {
        return true;
    }
    exceeds_busy_guard(candidate, meta, meta.cache_max_busy_ratio)
}

fn choose_global_least_load_with_cache_tiebreak(meta: &LoadBalanceMeta) -> Result<LoadBalanceDecision> {
    if meta.candidates.is_empty() {
        return Err(DiscoveryError::Invalid("load balance has no candidates".into()));
    }
    let max_busy = meta.cache_max_busy_ratio.max(0.0);
    let allow_cache_tiebreak =
        max_busy > 0.0 && !matches!(meta.balance.strategy, AffinityBalanceStrategy::LoadOnly);
    let start = (meta.selection_tick % meta.candidates.len() as u64) as usize;
    let metrics: smallvec::SmallVec<[(bool, bool, usize, Option<f64>, f64, f64, f64, bool, usize, usize, usize); 16]> = meta
        .candidates
        .iter()
        .map(|candidate| {
            (
                fresh(candidate, meta),
                exceeds_busy_guard(candidate, meta, max_busy),
                request_load(candidate, meta),
                kv_available(candidate, meta),
                busy_ratio(candidate, meta),
                if allow_cache_tiebreak {
                    weighted_cache_affinity(meta, candidate)
                } else {
                    0.0
                },
                if allow_cache_tiebreak {
                    candidate.prefix_affinity_score
                } else {
                    0.0
                },
                allow_cache_tiebreak && meta.balance.prefer_colocation && candidate.co_located_with_upstream,
                candidate.pending_dispatches,
                inflight_uncached_tokens(candidate, meta),
                candidate.cache_uncached_tokens,
            )
        })
        .collect();
    let has_token_work_signal = metrics
        .iter()
        .any(|(is_fresh, _, _, kv, _, _, _, _, _, inflight_tok, _)| {
            *is_fresh && kv.is_none_or(|v| v > 0.0) && *inflight_tok > 0
        });
    let mut best = start;
    for offset in 1..meta.candidates.len() {
        let index = (start + offset) % meta.candidates.len();
        let (af, aover, ar, av, abusy, aaff, aprefix, acoloc, ap, atok, auncached) = metrics[index];
        let (bf, bover, br, bv, bbusy, baff, bprefix, bcoloc, bp, btok, buncached) = metrics[best];
        let mut order = bf.cmp(&af);
        if order.is_eq() && af {
            order = bv.is_some_and(|v| v > 0.0).cmp(&av.is_some_and(|v| v > 0.0));
            if order.is_eq() {
                order = aover.cmp(&bover);
            }
            if order.is_eq() && has_token_work_signal {
                let a_work = atok.saturating_add(auncached);
                let b_work = btok.saturating_add(buncached);
                order = a_work.cmp(&b_work);
            }
            if order.is_eq() {
                order = ar.cmp(&br);
            }
            if order.is_eq() {
                order = abusy.total_cmp(&bbusy);
            }
            if order.is_eq() && allow_cache_tiebreak {
                order = baff.total_cmp(&aaff);
            }
            if order.is_eq() && allow_cache_tiebreak {
                order = bprefix.total_cmp(&aprefix);
            }
            if order.is_eq() && allow_cache_tiebreak {
                order = bcoloc.cmp(&acoloc);
            }
            if order.is_eq() {
                order = bv.unwrap_or(0.0).total_cmp(&av.unwrap_or(0.0));
            }
        } else if order.is_eq() {
            order = ap.cmp(&bp);
        }
        if order.is_lt() {
            best = index;
        }
    }
    Ok(LoadBalanceDecision {
        target: meta.candidates[best].target.clone(),
    })
}

fn choose_cache_aware_with_load(meta: &LoadBalanceMeta) -> Option<LoadBalanceDecision> {
    if matches!(meta.balance.strategy, AffinityBalanceStrategy::LoadOnly)
        || meta.cache_max_busy_ratio <= 0.0
    {
        return None;
    }
    let has_cache_hit = meta.candidates.iter().any(|c| c.cache_matched_tokens > 0);
    let has_colocation = meta.balance.prefer_colocation
        && meta.candidates.iter().any(|c| c.co_located_with_upstream);
    if !has_cache_hit && !has_colocation {
        return None;
    }
    let start = (meta.selection_tick % meta.candidates.len() as u64) as usize;
    let metrics: smallvec::SmallVec<[(bool, usize, Option<f64>, f64, usize, usize, usize, bool, usize); 16]> =
        meta.candidates
            .iter()
            .map(|candidate| {
                (
                    fresh(candidate, meta),
                    request_load(candidate, meta),
                    kv_available(candidate, meta),
                    busy_ratio(candidate, meta),
                    candidate.cache_matched_tokens,
                    candidate.cache_device_tokens,
                    candidate.cache_host_tokens,
                    candidate.co_located_with_upstream,
                    inflight_uncached_tokens(candidate, meta),
                )
            })
            .collect();
    let min_load = metrics
        .iter()
        .filter(|(is_fresh, _, kv, _, _, _, _, _, _)| *is_fresh && kv.is_none_or(|v| v > 0.0))
        .map(|(_, load, _, _, _, _, _, _, _)| *load)
        .min()?;
    let max_allowed = min_load.saturating_add(meta.prefix_max_load_skew);
    let max_busy = meta.cache_max_busy_ratio;
    let max_coloc_load = min_load.saturating_add(meta.balance.colocation_max_load_skew);
    let max_load = metrics
        .iter()
        .filter(|(is_fresh, _, kv, _, _, _, _, _, _)| *is_fresh && kv.is_none_or(|v| v > 0.0))
        .map(|(_, load, _, _, _, _, _, _, _)| *load)
        .max()
        .unwrap_or(min_load);
    let load_span = max_load.saturating_sub(min_load).max(1) as f64;
    let (min_tok, max_tok) = metrics
        .iter()
        .enumerate()
        .filter(|(idx, (af, ar, av, _, _, _, _, _, _))| {
            *af
                && !av.is_some_and(|v| v <= 0.0)
                && *ar <= max_allowed
                && !exceeds_busy_guard(&meta.candidates[*idx], meta, max_busy)
        })
        .fold((usize::MAX, 0usize), |(lo, hi), (_, m)| (lo.min(m.8), hi.max(m.8)));
    let has_token_load_span = min_tok < max_tok;
    let tok_span = max_tok.saturating_sub(min_tok).max(1) as f64;
    let weighted_affinity = |matched: usize, dev: usize, host: usize| -> f64 {
        let other = matched.saturating_sub(dev.saturating_add(host));
        let other_w = meta.balance.host_tier_weight * 0.5;
        (dev as f64) * meta.balance.device_tier_weight
            + (host as f64) * meta.balance.host_tier_weight
            + (other as f64) * other_w
    };
    let max_weighted_affinity = metrics
        .iter()
        .enumerate()
        .filter(|(idx, (af, ar, av, _, _, _, _, _, _))| {
            *af
                && !av.is_some_and(|v| v <= 0.0)
                && *ar <= max_allowed
                && !exceeds_busy_guard(&meta.candidates[*idx], meta, max_busy)
        })
        .map(|(_, (_, _, _, _, matched, dev, host, _, _))| weighted_affinity(*matched, *dev, *host))
        .fold(0.0f64, f64::max);
    let tier_scale = meta
        .balance
        .device_tier_weight
        .max(meta.balance.host_tier_weight)
        .max(1e-9);
    let eligible_prompt_tokens = meta
        .candidates
        .iter()
        .enumerate()
        .filter(|(idx, _)| {
            let (af, ar, av, _, _, _, _, _, _) = metrics[*idx];
            af
                && !av.is_some_and(|v| v <= 0.0)
                && ar <= max_allowed
                && !exceeds_busy_guard(&meta.candidates[*idx], meta, max_busy)
        })
        .map(|(_, cand)| cand.cache_matched_tokens.saturating_add(cand.cache_uncached_tokens))
        .max()
        .unwrap_or(0);
    let affinity_denominator = max_weighted_affinity.max((eligible_prompt_tokens as f64) * tier_scale);

    if matches!(meta.balance.strategy, AffinityBalanceStrategy::Weighted) {
        let weight_sum = meta.balance.affinity_weight + meta.balance.load_weight;
        let (aff_w, load_w) = if weight_sum > 0.0 {
            (
                meta.balance.affinity_weight / weight_sum,
                meta.balance.load_weight / weight_sum,
            )
        } else {
            (0.0, 0.0)
        };
        let mut best: Option<(usize, f64)> = None;
        for offset in 0..meta.candidates.len() {
            let index = (start + offset) % meta.candidates.len();
            let (af, ar, av, abusy, amatched, adev, ahost, acoloc, atok) = metrics[index];
            if !af
                || av.is_some_and(|v| v <= 0.0)
                || ar > max_allowed
                || exceeds_busy_guard(&meta.candidates[index], meta, max_busy)
            {
                continue;
            }
            let aff_norm = if affinity_denominator > 0.0 {
                (weighted_affinity(amatched, adev, ahost) / affinity_denominator).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let req_rel_norm = 1.0 - (((ar.saturating_sub(min_load)) as f64) / load_span);
            let rel_load_norm = if has_token_load_span {
                let tok_rel_norm = 1.0 - (((atok.saturating_sub(min_tok)) as f64) / tok_span);
                let tok_w = crate::hyperparams::discovery::BALANCE_TOKEN_LOAD_WEIGHT;
                (1.0 - tok_w) * req_rel_norm + tok_w * tok_rel_norm
            } else {
                req_rel_norm
            };
            let has_capacity_limit = av.is_some()
                || meta
                .report(&meta.candidates[index])
                .is_some_and(|r| r.max_running_requests > 0);
            let load_norm = if has_capacity_limit {
                rel_load_norm * (1.0 - abusy.clamp(0.0, 1.0))
            } else {
                rel_load_norm
            };
            let coloc_term = if meta.balance.prefer_colocation && acoloc && ar <= max_coloc_load {
                meta.balance.colocation_bonus
            } else {
                0.0
            };
            let score = aff_w * aff_norm + load_w * load_norm + coloc_term;
            match best {
                None => best = Some((index, score)),
                Some((best_idx, best_score)) => {
                    let (_, br, bv, _, _, _, _, _, btok) = metrics[best_idx];
                    let mut order = best_score.total_cmp(&score);
                    if order.is_eq() {
                        order = atok.cmp(&btok);
                    }
                    if order.is_eq() {
                        order = ar.cmp(&br);
                    }
                    if order.is_eq() {
                        order = bv.unwrap_or(0.0).total_cmp(&av.unwrap_or(0.0));
                    }
                    if order.is_lt() {
                        best = Some((index, score));
                    }
                }
            }
        }
        return best.map(|(index, _)| LoadBalanceDecision {
            target: meta.candidates[index].target.clone(),
        });
    }

    let is_load_first = matches!(meta.balance.strategy, AffinityBalanceStrategy::LoadFirst);
    let mut best: Option<usize> = None;
    for offset in 0..meta.candidates.len() {
        let index = (start + offset) % meta.candidates.len();
        let (af, ar, av, _, amatched, adev, ahost, acoloc, atok) = metrics[index];
        if !af
            || av.is_some_and(|v| v <= 0.0)
            || ar > max_allowed
            || exceeds_busy_guard(&meta.candidates[index], meta, max_busy)
        {
            continue;
        }
        if has_cache_hit && !is_load_first && amatched == 0 {
            continue;
        }
        if !has_cache_hit && !acoloc {
            continue;
        }
        if !has_cache_hit && ar > max_coloc_load {
            continue;
        }
        let Some(best_idx) = best else {
            best = Some(index);
            continue;
        };
        let (_, br, bv, _, bmatched, bdev, bhost, bcoloc, btok) = metrics[best_idx];
        let order = match meta.balance.strategy {
            AffinityBalanceStrategy::LoadFirst => {
                let mut o = if has_token_load_span {
                    atok.cmp(&btok)
                } else {
                    std::cmp::Ordering::Equal
                };
                if o.is_eq() {
                    o = ar.cmp(&br);
                }
                if o.is_eq() {
                    o = amatched.cmp(&bmatched).reverse();
                }
                if o.is_eq() {
                    o = adev.cmp(&bdev).reverse();
                }
                if o.is_eq() {
                    o = ahost.cmp(&bhost).reverse();
                }
                if o.is_eq() && meta.balance.prefer_colocation {
                    o = acoloc.cmp(&bcoloc).reverse();
                }
                if o.is_eq() {
                    o = bv.unwrap_or(0.0).total_cmp(&av.unwrap_or(0.0));
                }
                o
            }
            AffinityBalanceStrategy::AffinityFirst | AffinityBalanceStrategy::Weighted | AffinityBalanceStrategy::LoadOnly => {
                let a_weighted = weighted_affinity(amatched, adev, ahost);
                let b_weighted = weighted_affinity(bmatched, bdev, bhost);
                let mut o = b_weighted.total_cmp(&a_weighted);
                if o.is_eq() {
                    o = amatched.cmp(&bmatched).reverse();
                }
                if o.is_eq() {
                    o = adev.cmp(&bdev).reverse();
                }
                if o.is_eq() {
                    o = ahost.cmp(&bhost).reverse();
                }
                if o.is_eq() && meta.balance.prefer_colocation {
                    o = acoloc.cmp(&bcoloc).reverse();
                }
                if o.is_eq() {
                    o = atok.cmp(&btok);
                }
                if o.is_eq() {
                    o = ar.cmp(&br);
                }
                if o.is_eq() {
                    o = bv.unwrap_or(0.0).total_cmp(&av.unwrap_or(0.0));
                }
                o
            }
        };
        if order.is_lt() {
            best = Some(index);
        }
    }
    best.map(|index| LoadBalanceDecision {
        target: meta.candidates[index].target.clone(),
    })
}

/// Cache-aware policy consuming Data Flow Top-K token hits (or empty list) and
/// combining with Control Flow request load, busy ratio, and KV headroom.
/// Falls back cleanly to `requests_and_kv` when Top-K is empty or all warm
/// replicas are overloaded.
pub fn requests_kv_cache_aware(meta: &LoadBalanceMeta) -> Result<LoadBalanceDecision> {
    if meta.candidates.is_empty() {
        return Err(DiscoveryError::Invalid("load balance has no candidates".into()));
    }
    if let Some(decision) = choose_cache_aware_with_load(meta) {
        return Ok(decision);
    }
    if meta.cache_max_busy_ratio > 0.0 {
        if let Some(decision) = choose_load_first_with_prefix_affinity(meta, true) {
            return Ok(decision);
        }
    }
    choose_global_least_load_with_cache_tiebreak(meta)
}
pub fn default_policy(meta:&LoadBalanceMeta)->Result<LoadBalanceDecision> {
    if meta.candidates.is_empty() {
        return Err(DiscoveryError::Invalid("load balance has no candidates".into()));
    }
    let start = (meta.selection_tick % meta.candidates.len() as u64) as usize;
    let mut any_kv = false;
    let metrics: smallvec::SmallVec<[(bool, usize, Option<f64>, usize); 16]> = meta
        .candidates
        .iter()
        .map(|candidate| {
            let kv = kv_available(candidate, meta);
            if kv.is_some() {
                any_kv = true;
            }
            (
                fresh(candidate, meta),
                request_load(candidate, meta),
                kv,
                candidate.pending_dispatches,
            )
        })
        .collect();
    let mut best = start;
    for offset in 1..meta.candidates.len() {
        let index = (start + offset) % meta.candidates.len();
        let (af, ar, av, ap) = metrics[index];
        let (bf, br, bv, bp) = metrics[best];
        let mut order = bf.cmp(&af);
        if order.is_eq() && af {
            if any_kv {
                order = bv.is_some_and(|v| v > 0.0).cmp(&av.is_some_and(|v| v > 0.0));
            }
            if order.is_eq() {
                order = ar.cmp(&br);
            }
            if order.is_eq() && any_kv {
                order = bv.unwrap_or(0.0).total_cmp(&av.unwrap_or(0.0));
            }
        } else if order.is_eq() {
            order = ap.cmp(&bp);
        }
        if order.is_lt() {
            best = index;
        }
    }
    Ok(LoadBalanceDecision {
        target: meta.candidates[best].target.clone(),
    })
}
pub fn resolve(name:Option<&str>)->Result<LoadBalance> { resolve_bound(name, false) }
pub fn resolve_native(name:Option<&str>)->Result<LoadBalance> { resolve_bound(name, true) }
fn resolve_bound(name:Option<&str>,native:bool)->Result<LoadBalance> {
    let Some(name)=name else {return Ok(default_policy);};
    let implementation=crate::extensions::linked_registry().resolve(name,serde_json::Value::Null)
        .map_err(|e|DiscoveryError::Invalid(e.to_string()))?;
    if native { implementation.execution_contract().require_native_framework("native routing policy", false).map_err(DiscoveryError::Invalid)?; }
    match implementation {
        crate::extensions::Implementation::LoadBalance(policy)|crate::extensions::Implementation::NativeLoadBalance(policy)=>Ok(policy),
        _=>Err(DiscoveryError::Invalid("_interface_loadbalance requires a Rust load_balance implementation".into())),
    }
}
pub fn register(registry:&crate::extensions::Registry)->crate::Result<()> {
    for (name,policy) in [
        ("load_balance.requests.v1",requests as LoadBalance),
        ("load_balance.requests_kv.v1",requests_and_kv as LoadBalance),
        ("load_balance.requests_kv_prefix.v1",requests_kv_prefix_affinity as LoadBalance),
        ("load_balance.requests_kv_cache_aware.v1",requests_kv_cache_aware as LoadBalance),
    ] {
        registry.register(name,std::sync::Arc::new(move |_|Ok(crate::extensions::Implementation::NativeLoadBalance(policy))))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::load::DpLoad;
    use serde_json::json;
    fn meta()->LoadBalanceMeta {
        let instance=RoleMeta {deployment:None,service_version:None,name:"worker".into(),ip:"127.0.0.1".into(),port:1,instance_id:"i".into(),boot_id:"b".into(),dp_size:2,
            node_world_size:1,node_rank:0,status:"healthy".into(),ipc_path:None,heartbeat_ts:Some(10.0),load_policy:None,memory_manager:None,
            load:Some(LoadReport {sequence:1,sampled_at:10.0,running_requests:3,max_running_requests:100,queued_requests:0,waiting_downstream:0,metrics:Default::default(),interface_metrics:Default::default(),interface_digests:Default::default(),
                dp:[("0".into(),DpLoad {running_requests:1,resources:json!({"p0":{"kinds":["kv"],"load":{"capacity":100,"available":0}}})}),
                    ("1".into(),DpLoad {running_requests:2,resources:json!({"p1":{"kinds":["kv"],"load":{"capacity":100,"available":80}}})})].into()})};
        LoadBalanceMeta {role:"worker".into(),interface:"run".into(),request:None,session_id:"s".into(),instances:vec![instance],
            candidates:(0..2).map(|dp|CandidateLoad {instance_index:0,pending_dispatches:0,pending_uncached_tokens:0,prefix_affinity_score:0.0,
                cache_matched_tokens:0,cache_device_tokens:0,cache_host_tokens:0,cache_uncached_tokens:0,co_located_with_upstream:false,
                target:RoleRouteCandidate {
                role:"worker".into(),instance_id:"i".into(),boot_id:"b".into(),ip:"127.0.0.1".into(),port:1,dp_idx:dp,ipc_path:None}}).collect(),
            now:10.1,max_age_s:1.0,selection_tick:0,selection_ordinal:0,requested_count:1,prefix_max_load_skew:2,cache_max_busy_ratio:0.85,
            balance:BalancePolicyConfig::default()}
    }
    #[test] fn prefix_affinity_is_load_first_and_respects_skew_and_kv_exhaustion() {
        let instance=RoleMeta {deployment:None,service_version:None,name:"worker".into(),ip:"127.0.0.1".into(),port:1,instance_id:"i".into(),boot_id:"b".into(),dp_size:3,
            node_world_size:1,node_rank:0,status:"healthy".into(),ipc_path:None,heartbeat_ts:Some(10.0),load_policy:None,memory_manager:None,
            load:Some(LoadReport {sequence:1,sampled_at:10.0,running_requests:4,max_running_requests:100,queued_requests:0,waiting_downstream:0,metrics:Default::default(),interface_metrics:Default::default(),interface_digests:Default::default(),
                dp:[
                    ("0".into(),DpLoad {running_requests:1,resources:json!({"p0":{"kinds":["kv"],"load":{"capacity":100,"available":80}}})}),
                    ("1".into(),DpLoad {running_requests:2,resources:json!({"p1":{"kinds":["kv"],"load":{"capacity":100,"available":80}}})}),
                    ("2".into(),DpLoad {running_requests:1,resources:json!({"p2":{"kinds":["kv"],"load":{"capacity":100,"available":0}}})}),
                ].into()})};
        let mut m = LoadBalanceMeta {role:"worker".into(),interface:"run".into(),request:None,session_id:"s".into(),instances:vec![instance],
            candidates:(0..3).map(|dp|CandidateLoad {instance_index:0,pending_dispatches:0,pending_uncached_tokens:0,prefix_affinity_score:0.0,
                cache_matched_tokens:0,cache_device_tokens:0,cache_host_tokens:0,cache_uncached_tokens:0,co_located_with_upstream:false,
                target:RoleRouteCandidate {
                role:"worker".into(),instance_id:"i".into(),boot_id:"b".into(),ip:"127.0.0.1".into(),port:1,dp_idx:dp,ipc_path:None}}).collect(),
            now:10.1,max_age_s:1.0,selection_tick:0,selection_ordinal:0,requested_count:1,prefix_max_load_skew:2,cache_max_busy_ratio:0.85,
            balance:BalancePolicyConfig { strategy: AffinityBalanceStrategy::LoadFirst, ..Default::default() }};
        // No prefix affinity -> dp 0 (min load=1, kv available).
        assert_eq!(requests_kv_prefix_affinity(&m).unwrap().target.dp_idx, 0);
        // Exhausted KV on dp 2 with warm prefix must be ignored; warm dp 1 within skew=2 wins over cold dp 0.
        m.candidates[2].prefix_affinity_score = 2000.0;
        m.candidates[1].prefix_affinity_score = 1000.0;
        assert_eq!(requests_kv_prefix_affinity(&m).unwrap().target.dp_idx, 1);
        // If dp 1 becomes overloaded beyond skew (2 + 2 = 4 > 1 + 2), fall back to cold dp 0.
        m.candidates[1].pending_dispatches = 2;
        assert_eq!(requests_kv_prefix_affinity(&m).unwrap().target.dp_idx, 0);
    }
    #[test] fn cache_aware_combines_topk_tokens_tier_and_load_guard() {
        let instance=RoleMeta {deployment:None,service_version:None,name:"worker".into(),ip:"127.0.0.1".into(),port:1,instance_id:"i".into(),boot_id:"b".into(),dp_size:3,
            node_world_size:1,node_rank:0,status:"healthy".into(),ipc_path:None,heartbeat_ts:Some(10.0),load_policy:None,memory_manager:None,
            load:Some(LoadReport {sequence:1,sampled_at:10.0,running_requests:4,max_running_requests:10,queued_requests:0,waiting_downstream:0,metrics:Default::default(),interface_metrics:Default::default(),interface_digests:Default::default(),
                dp:[
                    ("0".into(),DpLoad {running_requests:1,resources:json!({"p0":{"kinds":["kv"],"load":{"capacity":100,"available":80}}})}),
                    ("1".into(),DpLoad {running_requests:2,resources:json!({"p1":{"kinds":["kv"],"load":{"capacity":100,"available":80}}})}),
                    ("2".into(),DpLoad {running_requests:2,resources:json!({"p2":{"kinds":["kv"],"load":{"capacity":100,"available":80}}})}),
                ].into()})};
        let mut m = LoadBalanceMeta {role:"worker".into(),interface:"run".into(),request:None,session_id:"s".into(),instances:vec![instance],
            candidates:(0..3).map(|dp|CandidateLoad {instance_index:0,pending_dispatches:0,pending_uncached_tokens:0,prefix_affinity_score:0.0,
                cache_matched_tokens:0,cache_device_tokens:0,cache_host_tokens:0,cache_uncached_tokens:0,co_located_with_upstream:false,
                target:RoleRouteCandidate {
                role:"worker".into(),instance_id:"i".into(),boot_id:"b".into(),ip:"127.0.0.1".into(),port:1,dp_idx:dp,ipc_path:None}}).collect(),
            now:10.1,max_age_s:1.0,selection_tick:0,selection_ordinal:0,requested_count:1,prefix_max_load_skew:2,cache_max_busy_ratio:0.85,
            balance:BalancePolicyConfig::default()};
        // Empty Top-K -> falls back to requests_and_kv (dp 0, load=1)
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.dp_idx, 0);
        // dp 1 has 8192 host tokens, dp 2 has 8192 device tokens -> dp 2 wins on warmer tier
        m.candidates[1].cache_matched_tokens = 8192;
        m.candidates[1].cache_host_tokens = 8192;
        m.candidates[2].cache_matched_tokens = 8192;
        m.candidates[2].cache_device_tokens = 8192;
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.dp_idx, 2);
        // Overload dp 2 beyond skew (2 + 3 = 5 > 1 + 2) -> falls back to dp 1
        m.candidates[2].pending_dispatches = 3;
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.dp_idx, 1);
        // Overload dp 1 too -> falls back to cold least-loaded dp 0
        m.candidates[1].pending_dispatches = 3;
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.dp_idx, 0);
        // Cold request with co-location flag on a busier candidate must NOT skew away from least-loaded dp 0.
        m.candidates[1].cache_matched_tokens = 0;
        m.candidates[1].cache_host_tokens = 0;
        m.candidates[2].cache_matched_tokens = 0;
        m.candidates[2].cache_device_tokens = 0;
        m.candidates[1].pending_dispatches = 0;
        m.candidates[2].pending_dispatches = 0;
        m.candidates[1].co_located_with_upstream = true;
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.dp_idx, 0);
    }
    #[test] fn balance_strategy_controls_load_vs_affinity_tradeoff() {
        let instance = RoleMeta {
            deployment: None, service_version: None, name: "worker".into(), ip: "127.0.0.1".into(), port: 1,
            instance_id: "i".into(), boot_id: "b".into(), dp_size: 2, node_world_size: 1,
            node_rank: 0, status: "healthy".into(), ipc_path: None, heartbeat_ts: Some(10.0),
            load_policy: None, memory_manager: None,
            load: Some(LoadReport {
                sequence: 1, sampled_at: 10.0, running_requests: 3, max_running_requests: 16,
                queued_requests: 0, waiting_downstream: 0,
                metrics: Default::default(), interface_metrics: Default::default(), interface_digests: Default::default(),
                dp: [
                    ("0".into(), DpLoad { running_requests: 0, resources: json!({"p0":{"kinds":["kv"],"load":{"capacity":100,"available":90}}}) }),
                    ("1".into(), DpLoad { running_requests: 2, resources: json!({"p1":{"kinds":["kv"],"load":{"capacity":100,"available":90}}}) }),
                ].into(),
            }),
        };
        let mut m = LoadBalanceMeta {
            role: "worker".into(), interface: "run".into(), request: None, session_id: "s".into(),
            instances: vec![instance],
            candidates: (0..2).map(|dp| CandidateLoad {
                instance_index: 0, pending_dispatches: 0, pending_uncached_tokens: 0, prefix_affinity_score: 0.0,
                cache_matched_tokens: if dp == 1 { 4096 } else { 512 },
                cache_device_tokens: if dp == 1 { 4096 } else { 512 },
                cache_host_tokens: 0, cache_uncached_tokens: 0, co_located_with_upstream: false,
                target: RoleRouteCandidate {
                    role: "worker".into(), instance_id: "i".into(), boot_id: "b".into(),
                    ip: "127.0.0.1".into(), port: 1, dp_idx: dp, ipc_path: None,
                },
            }).collect(),
            now: 10.1, max_age_s: 1.0, selection_tick: 0, selection_ordinal: 0, requested_count: 1,
            prefix_max_load_skew: 4, cache_max_busy_ratio: 0.85,
            balance: BalancePolicyConfig::default(),
        };
        // AffinityFirst: dp 1 wins on 4096 vs 512 matched tokens despite load 2 vs 0.
        m.balance.strategy = AffinityBalanceStrategy::AffinityFirst;
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.dp_idx, 1);
        // LoadFirst: dp 0 wins on lower load (0 vs 2) even though dp 1 has more cache.
        m.balance.strategy = AffinityBalanceStrategy::LoadFirst;
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.dp_idx, 0);
        // LoadOnly: ignores affinity completely -> dp 0.
        m.balance.strategy = AffinityBalanceStrategy::LoadOnly;
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.dp_idx, 0);
        // Weighted with heavy load weight (0.8 vs 0.2) -> dp 0 wins.
        m.balance.strategy = AffinityBalanceStrategy::Weighted;
        m.balance.affinity_weight = 0.2;
        m.balance.load_weight = 0.8;
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.dp_idx, 0);
        // Weighted with heavy affinity weight (0.8 vs 0.2) -> dp 1 wins.
        m.balance.affinity_weight = 0.8;
        m.balance.load_weight = 0.2;
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.dp_idx, 1);
    }
    #[test] fn policies_use_distinct_resource_contracts_and_pack_instance_once() {
        let mut m=meta();assert_eq!(requests(&m).unwrap().target.dp_idx,0);assert_eq!(requests_and_kv(&m).unwrap().target.dp_idx,1);
        assert_eq!(m.instances.len(),1);m.candidates[0].pending_dispatches=3;assert_eq!(requests(&m).unwrap().target.dp_idx,1);
    }
    #[test] fn requests_and_kv_counts_evictable_idle_headroom_via_effective_available() {
        let mut m = meta();
        // dp 0 has 0 raw free slots because its LRU cache is full, but 90
        // slots are idle/reclaimable (`effective_available: 90`). With lower
        // running_requests (1 vs 2), dp 0 must NOT be starved as KV-exhausted.
        m.instances[0].load.as_mut().unwrap().dp.insert(
            "0".into(),
            DpLoad {
                running_requests: 1,
                resources: json!({"p0":{"kinds":["kv"],"load":{"capacity":100,"available":0,"effective_available":90}}}),
            },
        );
        assert_eq!(requests_and_kv(&m).unwrap().target.dp_idx, 0);
        // When all slots on dp 0 are actively pinned (effective_available == 0),
        // dp 0 is genuinely exhausted and traffic routes to dp 1.
        m.instances[0].load.as_mut().unwrap().dp.insert(
            "0".into(),
            DpLoad {
                running_requests: 0,
                resources: json!({"p0":{"kinds":["kv"],"load":{"capacity":100,"available":0,"effective_available":0}}}),
            },
        );
        assert_eq!(requests_and_kv(&m).unwrap().target.dp_idx, 1);
    }
    #[test] fn missing_and_stale_reports_use_pending_count_and_ties_rotate() {
        let mut m=meta();m.instances[0].load=None;m.candidates[0].pending_dispatches=1;
        assert_eq!(requests(&m).unwrap().target.dp_idx,1);
        m.candidates[0].pending_dispatches=0;m.selection_tick=1;assert_eq!(requests(&m).unwrap().target.dp_idx,1);
        let mut m=meta();m.now=20.0;m.selection_tick=1;assert_eq!(requests(&m).unwrap().target.dp_idx,1);
    }
    #[test] fn returned_target_must_match_dp_and_incarnation() {
        let m=meta();let mut choice=requests(&m).unwrap();assert_eq!(m.validate_decision(&choice).unwrap(),0);
        choice.target.boot_id="restarted".into();assert!(m.validate_decision(&choice).is_err());
        choice=requests(&m).unwrap();choice.target.dp_idx=2;assert!(m.validate_decision(&choice).is_err());
        assert!(resolve(Some("not.linked")).is_err());
    }

    #[test]
    fn load_first_does_not_skip_cold_idle_candidates() {
        let mut m = meta();
        m.balance.strategy = AffinityBalanceStrategy::LoadFirst;
        // dp 0 is warm (high cache hit) but busy; dp 1 is cold (0 matched) and idle.
        m.instances[0].load.as_mut().unwrap().dp.get_mut("0").unwrap().running_requests = 4;
        m.instances[0].load.as_mut().unwrap().dp.get_mut("1").unwrap().running_requests = 0;
        m.candidates[0].cache_matched_tokens = 2048;
        m.candidates[0].cache_device_tokens = 2048;
        m.candidates[1].cache_matched_tokens = 0;
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.dp_idx, 1);
    }

    #[test]
    fn weighted_strategy_excludes_overloaded_candidate_from_affinity_denominator_and_scales_dp_capacity() {
        // Three distinct instances:
        // - inst-0 (dp_size=2): instance-wide running_requests=18 / max=20 => busy_ratio=0.90 > 0.80,
        //   even though dp 0 only reports 9 running_requests. Huge cache hit (100_000).
        // - inst-1: running=1 / max=20 (busy=0.05), moderate cache hit (512).
        // - inst-2: running=0 / max=20 (busy=0.00), 0 cache hit.
        // With large prefix_max_load_skew (20), ONLY busy_ratio excludes inst-0;
        // excluding inst-0 from max_weighted_affinity lets inst-1 achieve aff_norm=1.0 and beat inst-2.
        let mut m = meta();
        m.balance.strategy = AffinityBalanceStrategy::Weighted;
        m.balance.affinity_weight = 0.8;
        m.balance.load_weight = 0.2;
        m.cache_max_busy_ratio = 0.8;
        m.prefix_max_load_skew = 20;
        let base_meta = m.instances[0].clone();
        let mk_inst = |idx: usize, dp_size: i64, total_run: usize, dp0_run: usize| -> RoleMeta {
            let mut dp = std::collections::BTreeMap::new();
            dp.insert("0".into(), DpLoad { running_requests: dp0_run, resources: json!({}) });
            if dp_size > 1 {
                dp.insert("1".into(), DpLoad { running_requests: total_run.saturating_sub(dp0_run), resources: json!({}) });
            }
            RoleMeta {
                instance_id: format!("inst-{idx}"),
                boot_id: format!("b-{idx}"),
                ip: format!("10.0.0.{}", idx + 1),
                port: 10000 + idx as i64,
                dp_size,
                load: Some(LoadReport {
                    sequence: 1,
                    sampled_at: 10.0,
                    running_requests: total_run,
                    max_running_requests: 20,
                    queued_requests: 0,
                    waiting_downstream: 0,
                    metrics: Default::default(),
                    interface_metrics: Default::default(),
                    interface_digests: Default::default(),
                    dp,
                }),
                ..base_meta.clone()
            }
        };
        m.instances = vec![
            mk_inst(0, 2, 18, 9),
            mk_inst(1, 1, 1, 1),
            mk_inst(2, 1, 0, 0),
        ];
        m.candidates = (0..3)
            .map(|idx| CandidateLoad {
                target: RoleRouteCandidate {
                    role: "w".into(),
                    instance_id: format!("inst-{idx}"),
                    boot_id: format!("b-{idx}"),
                    ip: format!("10.0.0.{}", idx + 1),
                    port: 10000 + idx as i64,
                    dp_idx: 0,
                    ipc_path: None,
                },
                instance_index: idx,
                pending_dispatches: 0,
                pending_uncached_tokens: 0,
                prefix_affinity_score: 0.0,
                cache_matched_tokens: match idx { 0 => 100_000, 1 => 512, _ => 0 },
                cache_device_tokens: match idx { 0 => 100_000, 1 => 512, _ => 0 },
                cache_host_tokens: 0,
                cache_uncached_tokens: 0,
                co_located_with_upstream: false,
            })
            .collect();
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.instance_id, "inst-1");
    }

    #[test]
    fn weighted_strategy_normalizes_hit_against_prompt_tokens_and_respects_capacity_headroom() {
        let mut m = meta();
        m.balance.strategy = AffinityBalanceStrategy::Weighted;
        m.balance.affinity_weight = 0.7;
        m.balance.load_weight = 0.3;
        m.cache_max_busy_ratio = 0.85;
        m.prefix_max_load_skew = 4;
        let base_meta = m.instances[0].clone();
        let mk_inst = |idx: usize, run: usize, max_run: i64| -> RoleMeta {
            RoleMeta {
                instance_id: format!("inst-{idx}"),
                boot_id: format!("b-{idx}"),
                ip: format!("10.0.0.{}", idx + 1),
                port: 11000 + idx as i64,
                dp_size: 1,
                load: Some(LoadReport {
                    sequence: 1,
                    sampled_at: 10.0,
                    running_requests: run,
                    max_running_requests: max_run,
                    queued_requests: 0,
                    waiting_downstream: 0,
                    metrics: Default::default(),
                    interface_metrics: Default::default(),
                    interface_digests: Default::default(),
                    dp: [("0".into(), DpLoad { running_requests: run, resources: json!({}) })].into(),
                }),
                ..base_meta.clone()
            }
        };
        // inst-0 is idle & cold; inst-1 is 50% busy with only a 64/4096 (1.56%) cache hit.
        // Idle inst-0 must win instead of inflating a 1.56% hit to aff_norm=1.0.
        m.instances = vec![mk_inst(0, 0, 4), mk_inst(1, 2, 4)];
        m.candidates = vec![
            CandidateLoad {
                target: RoleRouteCandidate {
                    role: "w".into(), instance_id: "inst-0".into(), boot_id: "b-0".into(),
                    ip: "10.0.0.1".into(), port: 11000, dp_idx: 0, ipc_path: None,
                },
                instance_index: 0, pending_dispatches: 0, pending_uncached_tokens: 0, prefix_affinity_score: 0.0,
                cache_matched_tokens: 0, cache_device_tokens: 0, cache_host_tokens: 0,
                cache_uncached_tokens: 4096, co_located_with_upstream: false,
            },
            CandidateLoad {
                target: RoleRouteCandidate {
                    role: "w".into(), instance_id: "inst-1".into(), boot_id: "b-1".into(),
                    ip: "10.0.0.2".into(), port: 11001, dp_idx: 0, ipc_path: None,
                },
                instance_index: 1, pending_dispatches: 0, pending_uncached_tokens: 0, prefix_affinity_score: 0.0,
                cache_matched_tokens: 64, cache_device_tokens: 64, cache_host_tokens: 0,
                cache_uncached_tokens: 4032, co_located_with_upstream: false,
            },
        ];
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.instance_id, "inst-0");

        // When inst-1 has a strong 3072/4096 (75%) cache hit, warm inst-1 wins.
        m.candidates[1].cache_matched_tokens = 3072;
        m.candidates[1].cache_device_tokens = 3072;
        m.candidates[1].cache_uncached_tokens = 1024;
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.instance_id, "inst-1");

        // Equal running count (2 vs 2) and equal cache hits across heterogeneous capacities (4 vs 16):
        // higher-headroom inst-1 (busy=0.125) beats tighter inst-0 (busy=0.50).
        m.instances = vec![mk_inst(0, 2, 4), mk_inst(1, 2, 16)];
        m.candidates[0].cache_matched_tokens = 2048;
        m.candidates[0].cache_device_tokens = 2048;
        m.candidates[0].cache_uncached_tokens = 2048;
        m.candidates[1].cache_matched_tokens = 2048;
        m.candidates[1].cache_device_tokens = 2048;
        m.candidates[1].cache_uncached_tokens = 2048;
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.instance_id, "inst-1");
    }

    #[test]
    fn affinity_first_honors_device_vs_host_tier_weights() {
        let mut m = meta();
        m.balance.strategy = AffinityBalanceStrategy::AffinityFirst;
        m.balance.device_tier_weight = 1.0;
        m.balance.host_tier_weight = 0.5;
        m.instances[0].load.as_mut().unwrap().dp.get_mut("0").unwrap().resources =
            json!({"p0":{"kinds":["kv"],"load":{"capacity":100,"available":80}}});
        // dp 0 has 1000 GPU tokens (weighted=1000); dp 1 has 1500 Host tokens (weighted=750).
        m.candidates[0].cache_matched_tokens = 1000;
        m.candidates[0].cache_device_tokens = 1000;
        m.candidates[0].cache_host_tokens = 0;
        m.candidates[1].cache_matched_tokens = 1500;
        m.candidates[1].cache_device_tokens = 0;
        m.candidates[1].cache_host_tokens = 1500;
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.dp_idx, 0);
    }

    #[test]
    fn busy_ratio_includes_active_kv_utilization_and_ignores_evictable_cache() {
        let mut meta_cfg = meta();
        meta_cfg.cache_max_busy_ratio = 0.85;
        meta_cfg.prefix_max_load_skew = 4;
        let base = meta_cfg.instances[0].clone();
        let mk_inst = |idx: usize, run: usize, avail: u64, eff_avail: u64| -> RoleMeta {
            RoleMeta {
                instance_id: format!("inst-{idx}"),
                boot_id: format!("b-{idx}"),
                ip: format!("10.0.0.{}", idx + 1),
                port: 12000 + idx as i64,
                dp_size: 1,
                load: Some(LoadReport {
                    sequence: 1,
                    sampled_at: 10.0,
                    running_requests: run,
                    max_running_requests: 8,
                    queued_requests: 0,
                    waiting_downstream: 0,
                    metrics: Default::default(),
                    interface_metrics: Default::default(),
                    interface_digests: Default::default(),
                    dp: [(
                        "0".into(),
                        DpLoad {
                            running_requests: run,
                            resources: json!({"kv0": {"kinds": ["kv"], "load": {"capacity": 100, "available": avail, "effective_available": eff_avail}}}),
                        },
                    )]
                    .into(),
                }),
                ..base.clone()
            }
        };
        meta_cfg.instances = vec![mk_inst(0, 1, 8, 8), mk_inst(1, 1, 80, 80)];
        meta_cfg.candidates = (0..2)
            .map(|idx| CandidateLoad {
                target: RoleRouteCandidate {
                    role: "llm".into(),
                    instance_id: format!("inst-{idx}"),
                    boot_id: format!("b-{idx}"),
                    ip: format!("10.0.0.{}", idx + 1),
                    port: 12000 + idx as i64,
                    dp_idx: 0,
                    ipc_path: None,
                },
                instance_index: idx,
                pending_dispatches: 0,
                pending_uncached_tokens: 0,
                prefix_affinity_score: 0.0,
                cache_matched_tokens: if idx == 0 { 4096 } else { 0 },
                cache_device_tokens: if idx == 0 { 4096 } else { 0 },
                cache_host_tokens: 0,
                cache_uncached_tokens: 0,
                co_located_with_upstream: false,
            })
            .collect();
        assert_eq!(requests_kv_cache_aware(&meta_cfg).unwrap().target.instance_id, "inst-1");

        meta_cfg.instances[0] = mk_inst(0, 1, 0, 90);
        assert_eq!(requests_kv_cache_aware(&meta_cfg).unwrap().target.instance_id, "inst-0");
    }

    #[test]
    fn saturated_replicas_differentiate_by_queued_requests() {
        let mut meta_cfg = meta();
        let base = meta_cfg.instances[0].clone();
        let mk_inst = |idx: usize, run: usize, queued: usize| -> RoleMeta {
            RoleMeta {
                instance_id: format!("inst-{idx}"),
                boot_id: format!("b-{idx}"),
                ip: format!("10.0.0.{}", idx + 1),
                port: 13000 + idx as i64,
                dp_size: 1,
                load: Some(LoadReport {
                    sequence: 1,
                    sampled_at: 10.0,
                    running_requests: run,
                    max_running_requests: 4,
                    queued_requests: queued,
                    waiting_downstream: 3,
                    metrics: Default::default(),
                    interface_metrics: Default::default(),
                    interface_digests: Default::default(),
                    dp: [("0".into(), DpLoad { running_requests: run, resources: json!({}) })].into(),
                }),
                ..base.clone()
            }
        };
        meta_cfg.instances = vec![mk_inst(0, 4, 6), mk_inst(1, 4, 1)];
        meta_cfg.candidates = (0..2)
            .map(|idx| CandidateLoad {
                target: RoleRouteCandidate {
                    role: "llm_prefill".into(),
                    instance_id: format!("inst-{idx}"),
                    boot_id: format!("b-{idx}"),
                    ip: format!("10.0.0.{}", idx + 1),
                    port: 13000 + idx as i64,
                    dp_idx: 0,
                    ipc_path: None,
                },
                instance_index: idx,
                pending_dispatches: 0,
                pending_uncached_tokens: 0,
                prefix_affinity_score: 0.0,
                cache_matched_tokens: 0,
                cache_device_tokens: 0,
                cache_host_tokens: 0,
                cache_uncached_tokens: 0,
                co_located_with_upstream: false,
            })
            .collect();
        assert_eq!(requests_kv_cache_aware(&meta_cfg).unwrap().target.instance_id, "inst-1");
    }

    #[test]
    fn queue_threshold_above_one_and_global_saturation_least_load_with_cache_tiebreak() {
        let mut meta_cfg = meta();
        meta_cfg.prefix_max_load_skew = 4;
        let base = meta_cfg.instances[0].clone();
        let mk_inst = |idx: usize, run: usize, queued: usize| -> RoleMeta {
            RoleMeta {
                instance_id: format!("inst-{idx}"),
                boot_id: format!("b-{idx}"),
                ip: format!("10.0.0.{}", idx + 1),
                port: 14000 + idx as i64,
                dp_size: 1,
                load: Some(LoadReport {
                    sequence: 1,
                    sampled_at: 10.0,
                    running_requests: run,
                    max_running_requests: 4,
                    queued_requests: queued,
                    waiting_downstream: 0,
                    metrics: Default::default(),
                    interface_metrics: Default::default(),
                    interface_digests: Default::default(),
                    dp: [("0".into(), DpLoad { running_requests: run, resources: json!({}) })].into(),
                }),
                ..base.clone()
            }
        };
        meta_cfg.candidates = (0..2)
            .map(|idx| CandidateLoad {
                target: RoleRouteCandidate {
                    role: "llm_prefill".into(),
                    instance_id: format!("inst-{idx}"),
                    boot_id: format!("b-{idx}"),
                    ip: format!("10.0.0.{}", idx + 1),
                    port: 14000 + idx as i64,
                    dp_idx: 0,
                    ipc_path: None,
                },
                instance_index: idx,
                pending_dispatches: 0,
                pending_uncached_tokens: 0,
                prefix_affinity_score: 0.0,
                cache_matched_tokens: if idx == 0 { 4096 } else { 0 },
                cache_device_tokens: if idx == 0 { 4096 } else { 0 },
                cache_host_tokens: 0,
                cache_uncached_tokens: if idx == 0 { 0 } else { 4096 },
                co_located_with_upstream: false,
            })
            .collect();

        meta_cfg.cache_max_busy_ratio = 1.5;
        meta_cfg.instances = vec![mk_inst(0, 4, 1), mk_inst(1, 2, 0)];
        assert_eq!(requests_kv_cache_aware(&meta_cfg).unwrap().target.instance_id, "inst-0");

        meta_cfg.instances = vec![mk_inst(0, 4, 3), mk_inst(1, 2, 0)];
        assert_eq!(requests_kv_cache_aware(&meta_cfg).unwrap().target.instance_id, "inst-1");

        meta_cfg.instances = vec![mk_inst(0, 4, 5), mk_inst(1, 4, 2)];
        assert_eq!(requests_kv_cache_aware(&meta_cfg).unwrap().target.instance_id, "inst-1");

        meta_cfg.selection_tick = 1;
        meta_cfg.instances = vec![mk_inst(0, 4, 3), mk_inst(1, 4, 3)];
        assert_eq!(requests_kv_cache_aware(&meta_cfg).unwrap().target.instance_id, "inst-0");
    }

    #[test]
    fn session_binding_migrates_when_overloaded_or_load_only_and_stays_when_healthy() {
        let mut meta_cfg = meta();
        meta_cfg.cache_max_busy_ratio = 0.85;
        let base = meta_cfg.instances[0].clone();
        let mk_inst = |idx: usize, run: usize, queued: usize, eff_avail: u64| -> RoleMeta {
            RoleMeta {
                instance_id: format!("inst-{idx}"),
                boot_id: format!("b-{idx}"),
                ip: format!("10.0.0.{}", idx + 1),
                port: 15000 + idx as i64,
                dp_size: 1,
                load: Some(LoadReport {
                    sequence: 1,
                    sampled_at: 10.0,
                    running_requests: run,
                    max_running_requests: 4,
                    queued_requests: queued,
                    waiting_downstream: 0,
                    metrics: Default::default(),
                    interface_metrics: Default::default(),
                    interface_digests: Default::default(),
                    dp: [(
                        "0".into(),
                        DpLoad {
                            running_requests: run,
                            resources: json!({"kv0": {"kinds": ["kv"], "load": {"capacity": 100, "available": eff_avail, "effective_available": eff_avail}}}),
                        },
                    )]
                    .into(),
                }),
                ..base.clone()
            }
        };
        meta_cfg.candidates = (0..2)
            .map(|idx| CandidateLoad {
                target: RoleRouteCandidate {
                    role: "llm".into(),
                    instance_id: format!("inst-{idx}"),
                    boot_id: format!("b-{idx}"),
                    ip: format!("10.0.0.{}", idx + 1),
                    port: 15000 + idx as i64,
                    dp_idx: 0,
                    ipc_path: None,
                },
                instance_index: idx,
                pending_dispatches: 0,
                pending_uncached_tokens: 0,
                prefix_affinity_score: 0.0,
                cache_matched_tokens: 0,
                cache_device_tokens: 0,
                cache_host_tokens: 0,
                cache_uncached_tokens: 0,
                co_located_with_upstream: false,
            })
            .collect();

        meta_cfg.instances = vec![mk_inst(0, 2, 0, 80), mk_inst(1, 0, 0, 80)];
        assert!(!session_binding_should_migrate(&meta_cfg.candidates[0], &meta_cfg));

        meta_cfg.instances = vec![mk_inst(0, 4, 1, 80), mk_inst(1, 0, 0, 80)];
        assert!(session_binding_should_migrate(&meta_cfg.candidates[0], &meta_cfg));

        meta_cfg.instances = vec![mk_inst(0, 1, 0, 5), mk_inst(1, 0, 0, 80)];
        assert!(session_binding_should_migrate(&meta_cfg.candidates[0], &meta_cfg));

        meta_cfg.instances = vec![mk_inst(0, 1, 0, 80), mk_inst(1, 0, 0, 80)];
        meta_cfg.balance.strategy = AffinityBalanceStrategy::LoadOnly;
        assert!(session_binding_should_migrate(&meta_cfg.candidates[0], &meta_cfg));

        meta_cfg.balance.strategy = AffinityBalanceStrategy::AffinityFirst;
        meta_cfg.cache_max_busy_ratio = 0.0;
        meta_cfg.candidates[0].cache_matched_tokens = 4096;
        meta_cfg.candidates[0].cache_device_tokens = 4096;
        assert!(session_binding_should_migrate(&meta_cfg.candidates[0], &meta_cfg));
        assert_eq!(requests_kv_cache_aware(&meta_cfg).unwrap().target.instance_id, "inst-1");
    }

    #[test]
    fn kv_available_prefers_primary_device_pool_over_full_cold_host_and_file_tiers() {
        let mut meta_cfg = meta();
        let base = meta_cfg.instances[0].clone();
        meta_cfg.instances = vec![RoleMeta {
            load: Some(LoadReport {
                sequence: 1,
                sampled_at: 10.0,
                running_requests: 1,
                max_running_requests: 8,
                queued_requests: 0,
                waiting_downstream: 0,
                metrics: Default::default(),
                interface_metrics: Default::default(),
                interface_digests: Default::default(),
                dp: [(
                    "0".into(),
                    DpLoad {
                        running_requests: 1,
                        resources: json!({
                            "gpu0": {"kinds": ["kv"], "location": {"storage": {"device": 0}}, "load": {"capacity": 100, "effective_available": 80}},
                            "ssd0": {"kinds": ["kv"], "location": {"storage": {"file": {"volume": "ssd"}}}, "load": {"capacity": 100, "effective_available": 0}}
                        }),
                    },
                )]
                .into(),
            }),
            ..base
        }];
        meta_cfg.candidates = vec![CandidateLoad {
            target: RoleRouteCandidate {
                role: "llm".into(),
                instance_id: "i".into(),
                boot_id: "b".into(),
                ip: "127.0.0.1".into(),
                port: 1,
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
        }];
        let util = kv_utilization(&meta_cfg.candidates[0], &meta_cfg);
        assert!((util - 0.20).abs() < 1e-6, "full cold SSD must not mask 80% free GPU KV, got util={util}");
    }

    #[test]
    fn sub_macro_rendezvous_weighted_keeps_warm_dp_and_overflows_to_second_choice() {
        let instance = RoleMeta {
            deployment: None,
            service_version: None,
            name: "worker".into(),
            ip: "127.0.0.1".into(),
            port: 1,
            instance_id: "i".into(),
            boot_id: "b".into(),
            dp_size: 3,
            node_world_size: 1,
            node_rank: 0,
            status: "healthy".into(),
            ipc_path: None,
            heartbeat_ts: Some(10.0),
            load_policy: None,
            memory_manager: None,
            load: Some(LoadReport {
                sequence: 1,
                sampled_at: 10.0,
                running_requests: 0,
                max_running_requests: 16,
                queued_requests: 0,
                waiting_downstream: 0,
                metrics: Default::default(),
                interface_metrics: Default::default(),
                interface_digests: Default::default(),
                dp: [
                    // dp 0 cached turn 1, so kv_available is slightly lower (95 vs 100)
                    ("0".into(), DpLoad { running_requests: 0, resources: json!({"p0":{"kinds":["kv"],"load":{"capacity":100,"available":95}}}) }),
                    ("1".into(), DpLoad { running_requests: 0, resources: json!({"p1":{"kinds":["kv"],"load":{"capacity":100,"available":100}}}) }),
                    ("2".into(), DpLoad { running_requests: 0, resources: json!({"p2":{"kinds":["kv"],"load":{"capacity":100,"available":100}}}) }),
                ].into(),
            }),
        };
        let mut m = LoadBalanceMeta {
            role: "worker".into(),
            interface: "prefill".into(),
            request: None,
            session_id: "s".into(),
            instances: vec![instance],
            candidates: [1.0, 0.5, 1.0 / 3.0]
                .into_iter()
                .enumerate()
                .map(|(dp, hrw)| CandidateLoad {
                    instance_index: 0,
                    pending_dispatches: 0,
                    pending_uncached_tokens: 0,
                    prefix_affinity_score: hrw,
                    cache_matched_tokens: 0,
                    cache_device_tokens: 0,
                    cache_host_tokens: 0,
                    cache_uncached_tokens: 0,
                    co_located_with_upstream: false,
                    target: RoleRouteCandidate {
                        role: "worker".into(),
                        instance_id: "i".into(),
                        boot_id: "b".into(),
                        ip: "127.0.0.1".into(),
                        port: 1,
                        dp_idx: dp as i64,
                        ipc_path: None,
                    },
                })
                .collect(),
            now: 10.1,
            max_age_s: 1.0,
            selection_tick: 0,
            selection_ordinal: 0,
            requested_count: 1,
            prefix_max_load_skew: 2,
            cache_max_busy_ratio: 0.85,
            balance: BalancePolicyConfig {
                strategy: AffinityBalanceStrategy::Weighted,
                affinity_weight: 0.6,
                load_weight: 0.4,
                ..Default::default()
            },
        };
        // Under Weighted and LoadFirst, dp 0 (HRW rank 1, slightly lower kv_available) wins over cold dp 1/2.
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.dp_idx, 0);
        m.balance.strategy = AffinityBalanceStrategy::LoadFirst;
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.dp_idx, 0);

        // When dp 0 exceeds skew (pending=3 > skew=2), deterministic HRW spills to 2nd choice dp 1 (not dp 2).
        m.balance.strategy = AffinityBalanceStrategy::Weighted;
        m.candidates[0].pending_dispatches = 3;
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.dp_idx, 1);

        // When dp 0 hits busy guard via KV exhaustion (90% used > 85%), also spills to dp 1.
        m.candidates[0].pending_dispatches = 0;
        m.instances[0].load.as_mut().unwrap().dp.get_mut("0").unwrap().resources =
            json!({"p0":{"kinds":["kv"],"load":{"capacity":100,"available":10}}});
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.dp_idx, 1);
    }

    #[test]
    fn inflight_uncached_tokens_prefers_lighter_token_queue_across_cold_and_warm_strategies() {
        let mk_inst = |idx: usize, running: usize, inflight_uncached: f64| -> RoleMeta {
            let mut iface_metrics = std::collections::BTreeMap::new();
            let mut gen_metrics = std::collections::BTreeMap::new();
            gen_metrics.insert(
                omni_native_runtime::limits::INFLIGHT_UNCACHED_TOKENS_METRIC.to_owned(),
                inflight_uncached,
            );
            iface_metrics.insert("generate".into(), gen_metrics);
            RoleMeta {
                deployment: None,
                service_version: None,
                name: "llm_prefill".into(),
                ip: format!("10.0.0.{}", idx + 1),
                port: 16000 + idx as i64,
                instance_id: format!("inst-{idx}"),
                boot_id: format!("b-{idx}"),
                dp_size: 1,
                node_world_size: 1,
                node_rank: 0,
                status: "healthy".into(),
                ipc_path: None,
                heartbeat_ts: Some(10.0),
                load_policy: Some("load_balance.requests_kv_cache_aware.v1".into()),
                memory_manager: None,
                load: Some(LoadReport {
                    sequence: 1,
                    sampled_at: 10.0,
                    running_requests: running,
                    max_running_requests: 16,
                    queued_requests: 0,
                    waiting_downstream: 0,
                    metrics: Default::default(),
                    interface_metrics: iface_metrics,
                    interface_digests: Default::default(),
                    dp: [(
                        "0".into(),
                        DpLoad {
                            running_requests: running,
                            resources: json!({"p0":{"kinds":["kv"],"load":{"capacity":100,"available":80}}}),
                        },
                    )]
                    .into(),
                }),
            }
        };
        // inst-0 has fewer requests (1) but is prefilling a heavy 16K uncached prompt;
        // inst-1 has 2 tiny requests (400 uncached tokens total).
        let mut m = LoadBalanceMeta {
            role: "llm_prefill".into(),
            interface: "generate".into(),
            request: None,
            session_id: "s-tok".into(),
            instances: vec![mk_inst(0, 1, 16_384.0), mk_inst(1, 2, 400.0)],
            candidates: (0..2)
                .map(|idx| CandidateLoad {
                    target: RoleRouteCandidate {
                        role: "llm_prefill".into(),
                        instance_id: format!("inst-{idx}"),
                        boot_id: format!("b-{idx}"),
                        ip: format!("10.0.0.{}", idx + 1),
                        port: 16000 + idx as i64,
                        dp_idx: 0,
                        ipc_path: None,
                    },
                    instance_index: idx,
                    pending_dispatches: 0,
                    pending_uncached_tokens: 0,
                    prefix_affinity_score: 0.0,
                    cache_matched_tokens: 0,
                    cache_device_tokens: 0,
                    cache_host_tokens: 0,
                    cache_uncached_tokens: 2048,
                    co_located_with_upstream: false,
                })
                .collect(),
            now: 10.1,
            max_age_s: 1.0,
            selection_tick: 0,
            selection_ordinal: 0,
            requested_count: 1,
            prefix_max_load_skew: 2,
            cache_max_busy_ratio: 1.2,
            balance: BalancePolicyConfig {
                strategy: AffinityBalanceStrategy::Weighted,
                affinity_weight: 0.65,
                load_weight: 0.35,
                ..Default::default()
            },
        };
        // Cold fallback: inst-1 (400 inflight uncached) beats inst-0 (16K inflight uncached) despite 2 vs 1 requests.
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.instance_id, "inst-1");

        // Equal warm hits under Weighted, LoadFirst, and AffinityFirst also prefer inst-1.
        for c in &mut m.candidates {
            c.cache_matched_tokens = 1024;
            c.cache_device_tokens = 1024;
            c.cache_uncached_tokens = 1024;
        }
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.instance_id, "inst-1");
        m.balance.strategy = AffinityBalanceStrategy::LoadFirst;
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.instance_id, "inst-1");
        m.balance.strategy = AffinityBalanceStrategy::AffinityFirst;
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.instance_id, "inst-1");

        // Pending local uncached dispatches between heartbeats also steer away from burst-loaded inst-1.
        m.instances = vec![mk_inst(0, 0, 0.0), mk_inst(1, 0, 0.0)];
        m.candidates[0].pending_uncached_tokens = 0;
        m.candidates[1].pending_uncached_tokens = 8192;
        m.balance.strategy = AffinityBalanceStrategy::Weighted;
        assert_eq!(requests_kv_cache_aware(&m).unwrap().target.instance_id, "inst-0");
    }
}
