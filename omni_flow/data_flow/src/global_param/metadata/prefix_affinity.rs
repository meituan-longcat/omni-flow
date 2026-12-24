//! Read-only, zero-filter Metaserver prefix affinity aggregation.
//!
//! Issues a single unmodified `query_ready_batch(pages)` against the existing
//! directory without adding role filters or extra Redis parameters. All
//! continuous-prefix counting, `endpoint -> Vec<role>` grouping (supporting one
//! Data Flow daemon hosting multiple roles), and Top-K selection execute
//! locally in Rust memory.
use super::*;
use crate::memory::StorageMedium;
use std::collections::{BTreeMap, HashMap};

pub const DEFAULT_CACHE_AFFINITY_TOP_K: usize = 3;
pub const DEFAULT_CACHE_AFFINITY_TIMEOUT_MS: u64 = 5;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrefixAffinityQuery {
    pub pages: Vec<PageIdentity>,
    pub page_tokens: usize,
    pub total_tokens: usize,
    /// Maps each live Data Flow endpoint (e.g. `"10.0.0.1:19001"`) to the list
    /// of roles hosted by that daemon. One daemon may host multiple roles.
    pub endpoint_roles: BTreeMap<String, Vec<String>>,
    /// Optional alias map (`member_mm_endpoint -> canonical_dp_endpoint`) for
    /// multi-node single-DP deployments (e.g. 2-node TP/PP/DCP) so hits stored
    /// on Node 1's MM credit the logical DP's canonical endpoint rather than
    /// being dropped as unknown providers.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub endpoint_aliases: BTreeMap<String, String>,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Optional per-role session-routed affinity endpoint (from Control Flow
    /// `SessionLoadBalance` / `omni:lb:sess:*`). When present, that endpoint's
    /// estimated matched tokens receive a floor of `min(session_assumed_hit_tokens,
    /// total_tokens)` — capturing local sub-macro (`< macro_page_tokens`) cache
    /// residency without publishing sub-macro pages to Redis!
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub session_affinity_endpoints: BTreeMap<String, String>,
    /// Token cap assumed warm on a session-routed endpoint (typically equal to
    /// `macro_page_tokens`, e.g. `8192`). Zero disables session hit credit.
    #[serde(default)]
    pub session_assumed_hit_tokens: usize,
    /// Optional per-role observed prefix token length from the session's last
    /// turn (`role_name -> last_prompt_tokens`). When present and `> 0`, bounds
    /// sub-macro session hit credit to `min(observed, session_assumed_hit_tokens,
    /// total_tokens)` so a sudden cold long follow-up turn is not over-credited
    /// as a 100% cache hit.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub session_observed_tokens: BTreeMap<String, usize>,
}

fn default_top_k() -> usize {
    DEFAULT_CACHE_AFFINITY_TOP_K
}

fn default_timeout_ms() -> u64 {
    DEFAULT_CACHE_AFFINITY_TIMEOUT_MS
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoleAffinityHit {
    pub endpoint: String,
    pub matched_tokens: usize,
    pub device_tokens: usize,
    pub host_tokens: usize,
    pub file_tokens: usize,
    pub uncached_tokens: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrefixAffinityResult {
    pub by_role: BTreeMap<String, Vec<RoleAffinityHit>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum TierRank {
    File = 1,
    Host = 2,
    Device = 3,
}

#[derive(Default)]
struct EndpointAccum {
    alive: bool,
    matched_pages: usize,
    device_pages: usize,
    host_pages: usize,
    file_pages: usize,
}

fn tier_of(row: &PublishedReplica) -> TierRank {
    match row.replica_key().ok().map(|k| k.location.storage) {
        Some(StorageMedium::Device { .. }) => TierRank::Device,
        Some(StorageMedium::Host { .. }) => TierRank::Host,
        Some(StorageMedium::File { .. }) | None => TierRank::File,
    }
}

/// Aggregate per-page ready replicas into per-role Top-K token counts purely in
/// memory. Returns empty lists for roles with zero matched tokens.
pub fn aggregate_prefix_affinity(
    page_replicas: &[Vec<PublishedReplica>],
    page_tokens: usize,
    total_tokens: usize,
    endpoint_roles: &BTreeMap<String, Vec<String>>,
    top_k: usize,
) -> PrefixAffinityResult {
    aggregate_prefix_affinity_with_aliases(
        page_replicas,
        page_tokens,
        total_tokens,
        endpoint_roles,
        &BTreeMap::new(),
        top_k,
    )
}

/// Aggregate per-page ready replicas into per-role Top-K token counts purely in
/// memory, canonicalizing multi-node member MM endpoints via `endpoint_aliases`.
pub fn aggregate_prefix_affinity_with_aliases(
    page_replicas: &[Vec<PublishedReplica>],
    page_tokens: usize,
    total_tokens: usize,
    endpoint_roles: &BTreeMap<String, Vec<String>>,
    endpoint_aliases: &BTreeMap<String, String>,
    top_k: usize,
) -> PrefixAffinityResult {
    let mut result = PrefixAffinityResult::default();
    for roles in endpoint_roles.values() {
        for role in roles {
            result.by_role.entry(role.clone()).or_default();
        }
    }
    if page_replicas.is_empty() || page_tokens == 0 || top_k == 0 || endpoint_roles.is_empty() {
        return result;
    }

    let mut accums: HashMap<&str, EndpointAccum> = endpoint_roles
        .keys()
        .map(|ep| {
            (
                ep.as_str(),
                EndpointAccum {
                    alive: true,
                    ..Default::default()
                },
            )
        })
        .collect();

    let mut page_best_tier: HashMap<&str, TierRank> = HashMap::with_capacity(accums.len());
    let mut tier_cache: HashMap<&str, TierRank, ahash::RandomState> =
        HashMap::with_hasher(ahash::RandomState::default());
    for rows in page_replicas {
        page_best_tier.clear();
        for row in rows {
            if row.state != "ready" {
                continue;
            }
            let canonical_provider = endpoint_aliases
                .get(row.provider.as_str())
                .map(String::as_str)
                .unwrap_or(row.provider.as_str());
            let Some(acc) = accums.get(canonical_provider) else {
                continue;
            };
            if !acc.alive {
                continue;
            }
            let tier = *tier_cache
                .entry(row.id.as_ref())
                .or_insert_with(|| tier_of(row));
            page_best_tier
                .entry(canonical_provider)
                .and_modify(|prev| {
                    if tier > *prev {
                        *prev = tier;
                    }
                })
                .or_insert(tier);
        }

        let mut any_alive = false;
        for (ep, acc) in accums.iter_mut() {
            if !acc.alive {
                continue;
            }
            if let Some(tier) = page_best_tier.get(*ep).copied() {
                acc.matched_pages += 1;
                match tier {
                    TierRank::Device => acc.device_pages += 1,
                    TierRank::Host => acc.host_pages += 1,
                    TierRank::File => acc.file_pages += 1,
                }
                any_alive = true;
            } else {
                acc.alive = false;
            }
        }
        if !any_alive {
            break;
        }
    }

    let clamp_tokens = |pages: usize| pages.saturating_mul(page_tokens).min(total_tokens);
    for (endpoint, roles) in endpoint_roles {
        let Some(acc) = accums.get(endpoint.as_str()) else {
            continue;
        };
        if acc.matched_pages == 0 {
            continue;
        }
        let matched_tokens = clamp_tokens(acc.matched_pages);
        let device_tokens = clamp_tokens(acc.device_pages).min(matched_tokens);
        let host_tokens = clamp_tokens(acc.host_pages).min(matched_tokens.saturating_sub(device_tokens));
        let file_tokens = matched_tokens.saturating_sub(device_tokens.saturating_add(host_tokens));
        let hit = RoleAffinityHit {
            endpoint: endpoint.clone(),
            matched_tokens,
            device_tokens,
            host_tokens,
            file_tokens,
            uncached_tokens: total_tokens.saturating_sub(matched_tokens),
        };
        for role in roles {
            result
                .by_role
                .entry(role.clone())
                .or_default()
                .push(hit.clone());
        }
    }

    for hits in result.by_role.values_mut() {
        hits.sort_by(|a, b| {
            b.matched_tokens
                .cmp(&a.matched_tokens)
                .then_with(|| b.device_tokens.cmp(&a.device_tokens))
                .then_with(|| b.host_tokens.cmp(&a.host_tokens))
                .then_with(|| a.endpoint.cmp(&b.endpoint))
        });
        hits.truncate(top_k);
    }
    result
}

/// Apply the session-routing sub-macro hit estimate (`min(session_assumed_hit_tokens,
/// total_tokens)`) to an aggregated `PrefixAffinityResult`.
///
/// When macro-page publication skips publishing sub-macro sequences (`< 8K` tokens)
/// to Redis, Control Flow session routing still pins multi-turn sessions onto their
/// warm local endpoint. Crediting that endpoint with `min(macro_tokens, total_tokens)`
/// allows both short/long Prefill branch routing (`decide_prefill_branch`) and
/// intra-cluster load-vs-cache balancing (`choose_cache_aware_with_load`) to factor
/// sub-macro local residency alongside Redis macro-page hits seamlessly.
pub fn merge_session_routing_credit(
    result: PrefixAffinityResult,
    total_tokens: usize,
    session_affinity_endpoints: &BTreeMap<String, String>,
    session_assumed_hit_tokens: usize,
    top_k: usize,
) -> PrefixAffinityResult {
    merge_session_routing_credit_with_observed(
        result,
        total_tokens,
        session_affinity_endpoints,
        &BTreeMap::new(),
        session_assumed_hit_tokens,
        top_k,
    )
}

pub fn merge_session_routing_credit_with_observed(
    mut result: PrefixAffinityResult,
    total_tokens: usize,
    session_affinity_endpoints: &BTreeMap<String, String>,
    session_observed_tokens: &BTreeMap<String, usize>,
    session_assumed_hit_tokens: usize,
    top_k: usize,
) -> PrefixAffinityResult {
    if total_tokens == 0 || session_assumed_hit_tokens == 0 || top_k == 0 || session_affinity_endpoints.is_empty() {
        return result;
    }
    let default_credit = session_assumed_hit_tokens.min(total_tokens);
    for (role, endpoint) in session_affinity_endpoints {
        if endpoint.is_empty() {
            continue;
        }
        let credit = match session_observed_tokens.get(role).copied().filter(|&v| v > 0) {
            Some(observed) => observed.min(default_credit),
            None => default_credit,
        };
        if credit == 0 {
            continue;
        }
        let hits = result.by_role.entry(role.clone()).or_default();
        if let Some(existing) = hits.iter_mut().find(|h| h.endpoint == *endpoint) {
            if credit > existing.matched_tokens {
                let delta = credit - existing.matched_tokens;
                existing.matched_tokens = credit;
                existing.device_tokens = existing.device_tokens.saturating_add(delta).min(credit);
                existing.uncached_tokens = total_tokens.saturating_sub(credit);
            }
        } else {
            hits.push(RoleAffinityHit {
                endpoint: endpoint.clone(),
                matched_tokens: credit,
                device_tokens: credit,
                host_tokens: 0,
                file_tokens: 0,
                uncached_tokens: total_tokens.saturating_sub(credit),
            });
        }
        hits.sort_by(|a, b| {
            b.matched_tokens
                .cmp(&a.matched_tokens)
                .then_with(|| b.device_tokens.cmp(&a.device_tokens))
                .then_with(|| b.host_tokens.cmp(&a.host_tokens))
                .then_with(|| a.endpoint.cmp(&b.endpoint))
        });
        hits.truncate(top_k);
    }
    result
}

impl RedisMetadata {
    /// Query per-role Top-K prefix cache affinity within a strict timeout budget.
    /// Uses unmodified `query_ready_batch` (zero extra Redis filter parameters).
    /// On timeout or metadata error, returns empty hit lists (fail-open routing).
    pub async fn query_prefix_affinity(&self, query: &PrefixAffinityQuery) -> PrefixAffinityResult {
        let mut empty = PrefixAffinityResult::default();
        for roles in query.endpoint_roles.values() {
            for role in roles {
                empty.by_role.entry(role.clone()).or_default();
            }
        }
        if query.top_k == 0 || query.endpoint_roles.is_empty() {
            return empty;
        }
        // Sub-macro prompts (`query.pages.is_empty()`) skip Redis completely
        // (0 RTT) and directly apply session-routing hit credit if configured!
        let base = if query.pages.is_empty() || query.page_tokens == 0 {
            empty
        } else {
            let timeout = Duration::from_millis(query.timeout_ms.max(1));
            let metadata = self.clone();
            let pages = query.pages.clone();
            let submitted = match omni_native_runtime::io::submit(async move {
                omni_native_runtime::io::timeout(timeout, metadata.query_logical_hot_pages(&pages)).await
            }) {
                Ok(pending) => pending,
                Err(_) => {
                    return merge_session_routing_credit_with_observed(
                        empty,
                        query.total_tokens,
                        &query.session_affinity_endpoints,
                        &query.session_observed_tokens,
                        query.session_assumed_hit_tokens,
                        query.top_k,
                    );
                }
            };
            match submitted.await {
                Some(Ok(Ok(rows))) => aggregate_prefix_affinity_with_aliases(
                    &rows,
                    query.page_tokens,
                    query.total_tokens,
                    &query.endpoint_roles,
                    &query.endpoint_aliases,
                    query.top_k,
                ),
                _ => empty,
            }
        };
        merge_session_routing_credit_with_observed(
            base,
            query.total_tokens,
            &query.session_affinity_endpoints,
            &query.session_observed_tokens,
            query.session_assumed_hit_tokens,
            query.top_k,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::Location;

    fn row(endpoint: &str, storage: StorageMedium) -> PublishedReplica {
        let key = ReplicaKey {
            location: Location {
                endpoint: endpoint.into(),
                epoch: 1,
                pool: "kv".into(),
                storage,
            },
            layout: "layout".into(),
        };
        PublishedReplica {
            id: PublishedReplica::id_for(&key).unwrap(),
            provider: endpoint.into(),
            epoch: "1".into(),
            layout: "layout".into(),
            generation: "1".into(),
            slot: "0".into(),
            bytes: "4096".into(),
            state: "ready".into(),
        }
    }

    #[test]
    fn groups_multi_role_endpoints_and_returns_top_k_tokens() {
        let mut endpoint_roles = BTreeMap::new();
        // Single MM hosting both prefill and decode
        endpoint_roles.insert("10.0.0.1:19001".into(), vec!["llm_prefill".into(), "llm".into()]);
        endpoint_roles.insert("10.0.0.2:19001".into(), vec!["llm_prefill".into()]);
        endpoint_roles.insert("10.0.0.3:19001".into(), vec!["llm_prefill".into()]);
        endpoint_roles.insert("10.0.0.4:19001".into(), vec!["llm_prefill".into()]);
        endpoint_roles.insert("10.0.0.5:19001".into(), vec!["llm_prefill_long".into()]);

        let dev = StorageMedium::Device { device: 0 };
        let host = StorageMedium::Host { numa: None, pinned: false };
        let pages = vec![
            // Page 0: ep1(dev), ep2(host), ep3(dev), ep4(host)
            vec![
                row("10.0.0.1:19001", dev.clone()),
                row("10.0.0.2:19001", host.clone()),
                row("10.0.0.3:19001", dev.clone()),
                row("10.0.0.4:19001", host.clone()),
            ],
            // Page 1: ep1(dev), ep2(host), ep3(host); ep4 stops at page 0
            vec![
                row("10.0.0.1:19001", dev.clone()),
                row("10.0.0.2:19001", host.clone()),
                row("10.0.0.3:19001", host.clone()),
            ],
            // Page 2: only ep1(host) and ep4(dev, but ep4 broke continuity at page 1)
            vec![
                row("10.0.0.1:19001", host.clone()),
                row("10.0.0.4:19001", dev.clone()),
            ],
        ];

        let res = aggregate_prefix_affinity(&pages, 4096, 10000, &endpoint_roles, 2);
        // llm_prefill_long had zero hits -> empty list
        assert!(res.by_role["llm_prefill_long"].is_empty());
        // llm (decode) shared MM with ep1 -> gets ep1's 10000 clamped tokens
        assert_eq!(res.by_role["llm"].len(), 1);
        assert_eq!(res.by_role["llm"][0].endpoint, "10.0.0.1:19001");
        assert_eq!(res.by_role["llm"][0].matched_tokens, 10000);
        assert_eq!(res.by_role["llm"][0].device_tokens, 8192);
        assert_eq!(res.by_role["llm"][0].host_tokens, 1808);
        assert_eq!(res.by_role["llm"][0].uncached_tokens, 0);

        // llm_prefill Top-2: ep1 (10000) > ep3 (8192, 4096 dev) > ep2 (8192, 0 dev)
        let pf = &res.by_role["llm_prefill"];
        assert_eq!(pf.len(), 2);
        assert_eq!(pf[0].endpoint, "10.0.0.1:19001");
        assert_eq!(pf[1].endpoint, "10.0.0.3:19001");
        assert_eq!(pf[1].matched_tokens, 8192);
        assert_eq!(pf[1].device_tokens, 4096);
        assert_eq!(pf[1].host_tokens, 4096);
        assert_eq!(pf[1].uncached_tokens, 1808);
    }

    #[test]
    fn session_routing_credit_estimates_min_macro_or_input_len_and_merges_with_macro_hits() {
        let mut endpoint_roles = BTreeMap::new();
        endpoint_roles.insert("10.0.0.1:19001".into(), vec!["llm_prefill".into()]);
        endpoint_roles.insert("10.0.0.2:19001".into(), vec!["llm_prefill".into()]);

        let mut session_ep = BTreeMap::new();
        session_ep.insert("llm_prefill".into(), "10.0.0.2:19001".into());

        // Case 1: Sub-macro prompt (3,000 tokens < 8,192): zero Redis macro hits,
        // session-routed endpoint gets exact credit = min(8192, 3000) = 3000!
        let sub_macro = merge_session_routing_credit(
            aggregate_prefix_affinity(&[], 8192, 3000, &endpoint_roles, 3),
            3000,
            &session_ep,
            8192,
            3,
        );
        assert_eq!(sub_macro.by_role["llm_prefill"].len(), 1);
        assert_eq!(sub_macro.by_role["llm_prefill"][0].endpoint, "10.0.0.2:19001");
        assert_eq!(sub_macro.by_role["llm_prefill"][0].matched_tokens, 3000);
        assert_eq!(sub_macro.by_role["llm_prefill"][0].uncached_tokens, 0);

        // Case 2: Long prompt (20,000 tokens): ep1 hits 2 macro blocks (16,384 tokens)
        // in Redis `:gb:`, while session-routed ep2 gets floor min(8192, 20000) = 8192.
        // Top-K ranks ep1 (16384) ahead of ep2 (8192), so macro hit wins over session floor!
        let dev = StorageMedium::Device { device: 0 };
        let macro_pages = vec![
            vec![row("10.0.0.1:19001", dev.clone())],
            vec![row("10.0.0.1:19001", dev)],
        ];
        let combined = merge_session_routing_credit(
            aggregate_prefix_affinity(&macro_pages, 8192, 20000, &endpoint_roles, 3),
            20000,
            &session_ep,
            8192,
            3,
        );
        let pf = &combined.by_role["llm_prefill"];
        assert_eq!(pf.len(), 2);
        assert_eq!(pf[0].endpoint, "10.0.0.1:19001");
        assert_eq!(pf[0].matched_tokens, 16384);
        assert_eq!(pf[0].uncached_tokens, 3616);
        assert_eq!(pf[1].endpoint, "10.0.0.2:19001");
        assert_eq!(pf[1].matched_tokens, 8192);
        assert_eq!(pf[1].uncached_tokens, 11808);
    }

    #[test]
    fn multi_node_dp_endpoint_aliases_attribute_peer_node_hits_to_canonical_dp() {
        let mut endpoint_roles = BTreeMap::new();
        endpoint_roles.insert("10.0.0.1:19001".into(), vec!["llm_prefill".into()]);
        let mut aliases = BTreeMap::new();
        aliases.insert("10.0.0.2:19001".into(), "10.0.0.1:19001".into());
        let dev = StorageMedium::Device { device: 0 };
        // Page 0 on Node 0 (10.0.0.1), Page 1 on Node 1 (10.0.0.2, split-DCP/PP member).
        let pages = vec![
            vec![row("10.0.0.1:19001", dev.clone())],
            vec![row("10.0.0.2:19001", dev)],
        ];
        let res = aggregate_prefix_affinity_with_aliases(&pages, 64, 128, &endpoint_roles, &aliases, 3);
        assert_eq!(res.by_role["llm_prefill"].len(), 1);
        assert_eq!(res.by_role["llm_prefill"][0].endpoint, "10.0.0.1:19001");
        assert_eq!(res.by_role["llm_prefill"][0].matched_tokens, 128);
        assert_eq!(res.by_role["llm_prefill"][0].device_tokens, 128);
    }

    #[test]
    fn observed_session_tokens_cap_sub_macro_credit_against_cold_spike() {
        let mut endpoint_roles = BTreeMap::new();
        endpoint_roles.insert("10.0.0.1:19001".into(), vec!["llm_prefill".into()]);
        let mut session_ep = BTreeMap::new();
        session_ep.insert("llm_prefill".into(), "10.0.0.1:19001".into());
        let mut observed = BTreeMap::new();
        observed.insert("llm_prefill".into(), 500usize);

        // Turn 1 was 500 tokens, Turn 2 jumps to 7500 tokens (< 8192 macro):
        // credit must stay capped at 500 (7000 uncached), not falsely 7500 (100% hit).
        let res = merge_session_routing_credit_with_observed(
            aggregate_prefix_affinity(&[], 8192, 7500, &endpoint_roles, 3),
            7500,
            &session_ep,
            &observed,
            8192,
            3,
        );
        let hit = &res.by_role["llm_prefill"][0];
        assert_eq!(hit.matched_tokens, 500);
        assert_eq!(hit.device_tokens, 500);
        assert_eq!(hit.uncached_tokens, 7000);
    }
}
