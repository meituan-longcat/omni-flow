//! Strategy-agnostic RDMA replica deduplication and balanced local-fanout planner.
//!
//! Shared by BOTH regular prefix/KV transfers (`RemoteMaterializer`: exact-layout,
//! cross-TP reshard, and frozen-range pulls) AND `PeerSession` direct/transform pulls.
//!
//! Redundancy across all distributed strategies collapses cleanly onto one physical
//! equivalence invariant (`ReplicaPayloadSignature`):
//! - **MLA redundancy**: replicated latent `slice_axes` + `TokenShard::Full` -> 1 RDMA read + local NVLink/Host fanout.
//! - **KVP / GQA replica redundancy** (`kvp_replica_size > 1`, or `head_tp_size > num_kv_heads`):
//!   ranks owning identical KV head `slice_axes` + `token_shard` collapse per head shard.
//! - **QCP** (`attn_cp_size > 1, attn_dcp_size == 1`): every CP rank owns `TokenShard::Full`;
//!   replicas with identical `slice_axes` collapse across CP ranks.
//! - **DCP** (`attn_dcp_size > 1`): `ComponentTokenShard::Cyclic { stride, first, interleave_size }`
//!   and `PageStripe` isolate distinct token shards (`first = 0` vs `first = 1`) while still
//!   deduplicating redundant KVP/GQA replicas within the same `first` shard.
//! - **Sharded GQA**: distinct `slice_axes` produce singleton classes (zero cross-dedup).
//! - **PP / DP / Hybrid (Full + SWA + Linear)**: per-component identity, `LayoutSpec`,
//!   `ComponentTokenShard`, and `PageStripe` preserve exact shard isolation while maximizing
//!   dedup within each replicated component group.

use crate::{
    core::layout::LayoutSpec,
    memory::StorageMedium,
    service::models::{ComponentTokenShard, PageStripe},
    types::{DataFlowError, Result},
};
use std::{
    collections::{HashMap, HashSet},
    hash::Hash,
};

/// Canonical layout fingerprint for replica equivalence. Uses the structural
/// `LayoutSpec` whenever registered (capturing tensor shape, dtype, `sub_axes`,
/// `slice_axes`, and codec), falling back to opaque `layout_id` only for raw
/// unregistered pools.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum LayoutEquivalence {
    Spec(LayoutSpec),
    OpaqueId(String),
}

impl LayoutEquivalence {
    pub fn from_opt(spec: Option<LayoutSpec>, layout_id: &str) -> Self {
        match spec {
            Some(layout) => Self::Spec(layout),
            None => Self::OpaqueId(layout_id.to_owned()),
        }
    }
}

/// Local delivery medium boundary controlling how a deduplicated group fans out
/// after its single remote RDMA read completes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DedupDeliveryDomain {
    /// GPUDirect RDMA into one primary GPU slot, then NVLink/PCIe D2D fanout
    /// to sibling GPU slots on the same node.
    DirectDevice,
    /// RDMA into one primary Host slot, then local Host memcpy fanout.
    DirectHost,
    /// RDMA into one shared Host staging buffer, then H2D/local fanout to ALL
    /// target slots (primary + siblings), cutting both RDMA and Host staging memory.
    Staged,
    /// Non-deduplicable target (e.g. File storage or caller opt-out).
    NoDedup(usize),
}

impl DedupDeliveryDomain {
    pub fn from_target(
        storage: &StorageMedium,
        remote_direct: bool,
        dedup_enabled: bool,
        unique_id: usize,
    ) -> Self {
        if !dedup_enabled {
            return Self::NoDedup(unique_id);
        }
        match (storage, remote_direct) {
            (StorageMedium::Device { .. }, true) => Self::DirectDevice,
            (StorageMedium::Host { .. }, true) => Self::DirectHost,
            (StorageMedium::Device { .. }, false) | (StorageMedium::Host { .. }, false) => {
                Self::Staged
            }
            (StorageMedium::File { .. }, _) => Self::NoDedup(unique_id),
        }
    }

    pub fn is_direct(&self) -> bool {
        matches!(self, Self::DirectDevice | Self::DirectHost)
    }
}

/// Complete physical byte-equivalence signature of a remote pull target.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReplicaPayloadSignature<C> {
    pub content: C,
    pub layout: LayoutEquivalence,
    pub token_shard: ComponentTokenShard,
    pub page_stripe: PageStripe,
    pub transfer_bytes: usize,
    pub delivery_domain: DedupDeliveryDomain,
}

/// One equivalent remote source capable of supplying a target's payload.
#[derive(Clone, Debug)]
pub struct DedupSourceCandidate<S> {
    /// Stable identity key used to deduplicate identical source descriptors
    /// contributed by multiple targets in the same equivalence class.
    pub source_key: String,
    /// Optional physical GPU/rank hint on the sender node for symmetric
    /// multi-NIC / multi-GPU load balancing.
    pub rank_hint: Option<u32>,
    pub source: S,
}

/// One local target submitted to the remote replica deduplication planner.
#[derive(Clone, Debug)]
pub struct DedupTargetInput<C, T, S> {
    pub signature: ReplicaPayloadSignature<C>,
    /// Optional local GPU/rank hint for byte-weighted multi-NIC primary balancing.
    pub local_device_hint: Option<u32>,
    pub target: T,
    pub sources: Vec<DedupSourceCandidate<S>>,
}

/// One deduplicated remote-pull unit: pull ONCE from `chosen_source` into
/// `primary` (or one shared staging buffer when `delivery_domain == Staged`),
/// then fan out locally to every target in `siblings`.
#[derive(Clone, Debug)]
pub struct DedupPullGroup<T, S> {
    pub delivery_domain: DedupDeliveryDomain,
    pub transfer_bytes: usize,
    pub chosen_source: S,
    pub primary: T,
    pub siblings: Vec<T>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DedupPlanStats {
    pub total_targets: usize,
    pub remote_pulls: usize,
    pub local_fanouts: usize,
    pub total_bytes: usize,
    pub saved_rdma_bytes: usize,
}

#[derive(Clone, Debug)]
pub struct DedupPlan<T, S> {
    pub groups: Vec<DedupPullGroup<T, S>>,
    pub stats: DedupPlanStats,
}

/// Unified runtime toggle for remote RDMA replica deduplication.
/// Checks `OMNI_FLOW_REMOTE_PULL_DEDUP` first and falls back to the legacy
/// `OMNI_FLOW_PEER_PULL_DEDUP` alias (default: enabled).
pub fn remote_pull_dedup_enabled() -> bool {
    let is_disabled = |raw: &str| {
        matches!(
            raw.trim(),
            "0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF"
        )
    };
    if let Ok(val) = std::env::var("OMNI_FLOW_REMOTE_PULL_DEDUP") {
        return !is_disabled(&val);
    }
    if let Ok(val) = std::env::var("OMNI_FLOW_PEER_PULL_DEDUP") {
        return !is_disabled(&val);
    }
    true
}

/// Extract a stable local/remote device index hint from `StorageMedium`.
pub fn storage_device_hint(storage: &StorageMedium) -> Option<u32> {
    storage.device_ordinal()
}

/// Collapse equivalent remote targets into deduplicated pull groups with
/// byte-weighted least-loaded primary selection across local GPUs/NICs and
/// affinity-preserving least-loaded source selection across redundant sender
/// GPUs/NICs.
pub fn plan_remote_replica_dedup<C, T, S>(
    inputs: Vec<DedupTargetInput<C, T, S>>,
    enabled: bool,
) -> Result<DedupPlan<T, S>>
where
    C: Eq + Hash,
{
    struct Accumulator<T, S> {
        delivery_domain: DedupDeliveryDomain,
        transfer_bytes: usize,
        members: Vec<(Option<u32>, T)>,
        sources: Vec<DedupSourceCandidate<S>>,
        seen_sources: HashSet<String, ahash::RandomState>,
    }

    let mut accumulators: Vec<Accumulator<T, S>> = Vec::with_capacity(inputs.len());
    let mut by_signature: HashMap<ReplicaPayloadSignature<C>, usize, ahash::RandomState> =
        HashMap::with_capacity_and_hasher(inputs.len(), ahash::RandomState::default());

    for (idx, input) in inputs.into_iter().enumerate() {
        if input.sources.is_empty() {
            return Err(DataFlowError::Invalid(
                "remote replica dedup target has no source candidates".into(),
            ));
        }
        let mut signature = input.signature;
        if !enabled {
            signature.delivery_domain = DedupDeliveryDomain::NoDedup(idx);
        }
        let group_idx = if matches!(signature.delivery_domain, DedupDeliveryDomain::NoDedup(_)) {
            let next_idx = accumulators.len();
            accumulators.push(Accumulator {
                delivery_domain: signature.delivery_domain,
                transfer_bytes: signature.transfer_bytes,
                members: Vec::with_capacity(1),
                sources: Vec::with_capacity(input.sources.len()),
                seen_sources: HashSet::with_hasher(ahash::RandomState::default()),
            });
            next_idx
        } else if let Some(&existing) = by_signature.get(&signature) {
            existing
        } else {
            let next_idx = accumulators.len();
            let delivery_domain = signature.delivery_domain;
            let transfer_bytes = signature.transfer_bytes;
            by_signature.insert(signature, next_idx);
            accumulators.push(Accumulator {
                delivery_domain,
                transfer_bytes,
                members: Vec::with_capacity(2),
                sources: Vec::with_capacity(input.sources.len()),
                seen_sources: HashSet::with_hasher(ahash::RandomState::default()),
            });
            next_idx
        };
        let acc = &mut accumulators[group_idx];
        acc.members.push((input.local_device_hint, input.target));
        for candidate in input.sources {
            if acc.seen_sources.insert(candidate.source_key.clone()) {
                acc.sources.push(candidate);
            }
        }
    }

    let mut local_device_load: HashMap<u32, u64, ahash::RandomState> =
        HashMap::with_hasher(ahash::RandomState::default());
    let mut remote_rank_load: HashMap<u32, u64, ahash::RandomState> =
        HashMap::with_hasher(ahash::RandomState::default());
    let mut remote_source_load: HashMap<String, u64, ahash::RandomState> =
        HashMap::with_hasher(ahash::RandomState::default());

    let mut groups = Vec::with_capacity(accumulators.len());
    let mut stats = DedupPlanStats::default();

    for mut acc in accumulators {
        let bytes = acc.transfer_bytes;
        let bytes_u64 = bytes as u64;
        let primary_pos = if acc.members.len() <= 1 || !acc.delivery_domain.is_direct() {
            0usize
        } else {
            acc.members
                .iter()
                .enumerate()
                .min_by_key(|(pos, (dev_hint, _))| {
                    let key = dev_hint.unwrap_or(*pos as u32);
                    (local_device_load.get(&key).copied().unwrap_or(0), *pos)
                })
                .map(|(pos, _)| pos)
                .unwrap_or(0)
        };
        let (primary_dev_hint, primary) = acc.members.remove(primary_pos);
        if acc.delivery_domain.is_direct() {
            let dev_key = primary_dev_hint.unwrap_or(primary_pos as u32);
            *local_device_load.entry(dev_key).or_insert(0) += bytes_u64;
        }
        let source_pos = if acc.sources.len() <= 1 {
            0usize
        } else {
            acc.sources
                .iter()
                .enumerate()
                .min_by_key(|(pos, cand)| {
                    let rank_load = cand
                        .rank_hint
                        .and_then(|r| remote_rank_load.get(&r).copied())
                        .unwrap_or(0);
                    let key_load = remote_source_load
                        .get(&cand.source_key)
                        .copied()
                        .unwrap_or(0);
                    let affinity_penalty = match (primary_dev_hint, cand.rank_hint) {
                        (Some(p), Some(s)) if p == s => 0u8,
                        _ => 1u8,
                    };
                    (rank_load, key_load, affinity_penalty, *pos)
                })
                .map(|(pos, _)| pos)
                .unwrap_or(0)
        };
        let chosen = acc.sources.swap_remove(source_pos);
        if let Some(rank) = chosen.rank_hint {
            *remote_rank_load.entry(rank).or_insert(0) += bytes_u64;
        }
        *remote_source_load.entry(chosen.source_key).or_insert(0) += bytes_u64;

        let siblings: Vec<T> = acc.members.into_iter().map(|(_, target)| target).collect();
        let fanout = siblings.len();
        stats.total_targets += 1 + fanout;
        stats.remote_pulls += 1;
        stats.local_fanouts += fanout;
        stats.total_bytes = stats.total_bytes.saturating_add(bytes.saturating_mul(1 + fanout));
        stats.saved_rdma_bytes = stats
            .saved_rdma_bytes
            .saturating_add(bytes.saturating_mul(fanout));

        groups.push(DedupPullGroup {
            delivery_domain: acc.delivery_domain,
            transfer_bytes: bytes,
            chosen_source: chosen.source,
            primary,
            siblings,
        });
    }

    Ok(DedupPlan { groups, stats })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::layout::{Codec, DType, TensorSchema};

    fn kv_layout(heads: &[&str], page_size: u64, head_dim: u64) -> LayoutSpec {
        LayoutSpec {
            version: 2,
            sub_axes: vec![vec!["kv".into()]],
            slice_axes: vec![heads.iter().map(|h| (*h).to_string()).collect()],
            tensor: TensorSchema {
                page_size,
                mid_shape: vec![],
                post_shape: vec![head_dim],
                dtype: DType::Bf16,
                dummy_prefix_rows: 0,
                sliding_window: None,
            },
            codec: Codec::L1Block {},
        }
    }

    fn src(rank: u32) -> DedupSourceCandidate<u32> {
        DedupSourceCandidate {
            source_key: format!("src_r{rank}"),
            rank_hint: Some(rank),
            source: rank,
        }
    }

    #[test]
    fn mla_tp4_dedups_4x_and_balances_both_sender_and_receiver_nics() {
        let latent = kv_layout(&["latent"], 64, 576);
        let mut inputs = Vec::new();
        // 8 layers on TP=4 MLA (asymmetric sender TP=2 -> receiver TP=4).
        for layer in 0..8u32 {
            for dst_rank in 0..4u32 {
                inputs.push(DedupTargetInput {
                    signature: ReplicaPayloadSignature {
                        content: (layer, 0u64),
                        layout: LayoutEquivalence::Spec(latent.clone()),
                        token_shard: ComponentTokenShard::Full,
                        page_stripe: PageStripe::FULL,
                        transfer_bytes: 73_728,
                        delivery_domain: DedupDeliveryDomain::DirectDevice,
                    },
                    local_device_hint: Some(dst_rank),
                    target: (layer, dst_rank),
                    sources: vec![src(0), src(1)],
                });
            }
        }
        let plan = plan_remote_replica_dedup(inputs, true).unwrap();
        assert_eq!(plan.stats.total_targets, 32);
        assert_eq!(plan.stats.remote_pulls, 8);
        assert_eq!(plan.stats.local_fanouts, 24);
        assert_eq!(plan.stats.saved_rdma_bytes, 24 * 73_728);

        let mut primary_counts = [0usize; 4];
        let mut src_counts = [0usize; 2];
        for g in &plan.groups {
            primary_counts[g.primary.1 as usize] += 1;
            src_counts[g.chosen_source as usize] += 1;
            assert_eq!(g.siblings.len(), 3);
        }
        // Every local GPU receives exactly 2/8 layers; every sender GPU sends 4/8.
        assert_eq!(primary_counts, [2, 2, 2, 2]);
        assert_eq!(src_counts, [4, 4]);
    }

    #[test]
    fn kvp_replica_tp4_gqa2_dedups_per_head_and_balances_all_4_gpus() {
        // TP=4 with 2 KV heads (KVP replica_size=2): {r0, r2} own h0, {r1, r3} own h1.
        // Byte-weighted least-loaded balancing must distribute primaries evenly across
        // ALL 4 GPUs (unlike naive `group_idx % len`, which would starve r1 & r2).
        let h0 = kv_layout(&["h0"], 64, 128);
        let h1 = kv_layout(&["h1"], 64, 128);
        let mut inputs = Vec::new();
        for layer in 0..4u32 {
            for (dst_rank, spec, srcs) in [
                (0u32, &h0, vec![src(0), src(2)]),
                (1u32, &h1, vec![src(1), src(3)]),
                (2u32, &h0, vec![src(0), src(2)]),
                (3u32, &h1, vec![src(1), src(3)]),
            ] {
                inputs.push(DedupTargetInput {
                    signature: ReplicaPayloadSignature {
                        content: (layer, 0u64),
                        layout: LayoutEquivalence::Spec(spec.clone()),
                        token_shard: ComponentTokenShard::Full,
                        page_stripe: PageStripe::FULL,
                        transfer_bytes: 32_768,
                        delivery_domain: DedupDeliveryDomain::DirectDevice,
                    },
                    local_device_hint: Some(dst_rank),
                    target: (layer, dst_rank),
                    sources: srcs,
                });
            }
        }
        let plan = plan_remote_replica_dedup(inputs, true).unwrap();
        assert_eq!(plan.stats.total_targets, 16);
        assert_eq!(plan.stats.remote_pulls, 8);
        assert_eq!(plan.stats.local_fanouts, 8);
        let mut primary_counts = [0usize; 4];
        let mut src_counts = [0usize; 4];
        for g in &plan.groups {
            primary_counts[g.primary.1 as usize] += 1;
            src_counts[g.chosen_source as usize] += 1;
            // Never cross-dedup h0 ({0,2}) with h1 ({1,3}).
            assert_eq!(g.primary.1 % 2, g.siblings[0].1 % 2);
            assert_eq!(g.chosen_source % 2, g.primary.1 % 2);
        }
        assert_eq!(primary_counts, [2, 2, 2, 2]);
        assert_eq!(src_counts, [2, 2, 2, 2]);
    }

    #[test]
    fn dcp_cyclic_never_cross_dedups_shards_but_still_dedups_same_shard_kvp_replicas() {
        // TP=4, DCP=2, KVP_replica=2 on identical slice_axes ["h0"]:
        // r0 & r2 hold Cyclic(stride=2, first=0); r1 & r3 hold Cyclic(stride=2, first=1).
        let h0 = kv_layout(&["h0"], 64, 128);
        let shard0 = ComponentTokenShard::Cyclic { stride: 2, first: 0, interleave_size: 1 };
        let shard1 = ComponentTokenShard::Cyclic { stride: 2, first: 1, interleave_size: 1 };
        let inputs = vec![
            DedupTargetInput {
                signature: ReplicaPayloadSignature {
                    content: ("kv_l0", 0u64),
                    layout: LayoutEquivalence::Spec(h0.clone()),
                    token_shard: shard0.clone(),
                    page_stripe: PageStripe::FULL,
                    transfer_bytes: 16_384,
                    delivery_domain: DedupDeliveryDomain::DirectDevice,
                },
                local_device_hint: Some(0),
                target: 0u32,
                sources: vec![src(0), src(2)],
            },
            DedupTargetInput {
                signature: ReplicaPayloadSignature {
                    content: ("kv_l0", 0u64),
                    layout: LayoutEquivalence::Spec(h0.clone()),
                    token_shard: shard1.clone(),
                    page_stripe: PageStripe::FULL,
                    transfer_bytes: 16_384,
                    delivery_domain: DedupDeliveryDomain::DirectDevice,
                },
                local_device_hint: Some(1),
                target: 1u32,
                sources: vec![src(1), src(3)],
            },
            DedupTargetInput {
                signature: ReplicaPayloadSignature {
                    content: ("kv_l0", 0u64),
                    layout: LayoutEquivalence::Spec(h0.clone()),
                    token_shard: shard0,
                    page_stripe: PageStripe::FULL,
                    transfer_bytes: 16_384,
                    delivery_domain: DedupDeliveryDomain::DirectDevice,
                },
                local_device_hint: Some(2),
                target: 2u32,
                sources: vec![src(0), src(2)],
            },
            DedupTargetInput {
                signature: ReplicaPayloadSignature {
                    content: ("kv_l0", 0u64),
                    layout: LayoutEquivalence::Spec(h0),
                    token_shard: shard1,
                    page_stripe: PageStripe::FULL,
                    transfer_bytes: 16_384,
                    delivery_domain: DedupDeliveryDomain::DirectDevice,
                },
                local_device_hint: Some(3),
                target: 3u32,
                sources: vec![src(1), src(3)],
            },
        ];
        let plan = plan_remote_replica_dedup(inputs, true).unwrap();
        assert_eq!(plan.stats.remote_pulls, 2);
        assert_eq!(plan.stats.local_fanouts, 2);
        // Group 0: {0, 2}, Group 1: {1, 3} -> NEVER mixed!
        assert_eq!(plan.groups[0].primary, 0);
        assert_eq!(plan.groups[0].siblings, vec![2]);
        assert_eq!(plan.groups[1].primary, 1);
        assert_eq!(plan.groups[1].siblings, vec![3]);
    }

    #[test]
    fn sharded_gqa_and_distinct_page_stripes_never_cross_dedup_and_hybrid_balances_by_bytes() {
        // Hybrid layer mix:
        // - full_l0 (replicated MLA, 64 KiB across r0, r1) -> dedups
        // - lin_l0 (sharded GDN heads h0 vs h1, 8 KiB) -> NO dedup
        // - striped_l0 (same LayoutSpec, PageStripe 0/2 vs 1/2) -> NO dedup
        let latent = kv_layout(&["latent"], 64, 512);
        let lin0 = kv_layout(&["lin_h0"], 1, 128);
        let lin1 = kv_layout(&["lin_h1"], 1, 128);
        let inputs = vec![
            DedupTargetInput {
                signature: ReplicaPayloadSignature {
                    content: ("full_l0", 0u64),
                    layout: LayoutEquivalence::Spec(latent.clone()),
                    token_shard: ComponentTokenShard::Full,
                    page_stripe: PageStripe::FULL,
                    transfer_bytes: 65_536,
                    delivery_domain: DedupDeliveryDomain::DirectDevice,
                },
                local_device_hint: Some(0),
                target: "full_r0",
                sources: vec![src(0)],
            },
            DedupTargetInput {
                signature: ReplicaPayloadSignature {
                    content: ("full_l0", 0u64),
                    layout: LayoutEquivalence::Spec(latent.clone()),
                    token_shard: ComponentTokenShard::Full,
                    page_stripe: PageStripe::FULL,
                    transfer_bytes: 65_536,
                    delivery_domain: DedupDeliveryDomain::DirectDevice,
                },
                local_device_hint: Some(1),
                target: "full_r1",
                sources: vec![src(0)],
            },
            DedupTargetInput {
                signature: ReplicaPayloadSignature {
                    content: ("lin_l0", 0u64),
                    layout: LayoutEquivalence::Spec(lin0),
                    token_shard: ComponentTokenShard::Full,
                    page_stripe: PageStripe::FULL,
                    transfer_bytes: 8_192,
                    delivery_domain: DedupDeliveryDomain::DirectDevice,
                },
                local_device_hint: Some(0),
                target: "lin_r0",
                sources: vec![src(0)],
            },
            DedupTargetInput {
                signature: ReplicaPayloadSignature {
                    content: ("lin_l0", 0u64),
                    layout: LayoutEquivalence::Spec(lin1),
                    token_shard: ComponentTokenShard::Full,
                    page_stripe: PageStripe::FULL,
                    transfer_bytes: 8_192,
                    delivery_domain: DedupDeliveryDomain::DirectDevice,
                },
                local_device_hint: Some(1),
                target: "lin_r1",
                sources: vec![src(1)],
            },
            DedupTargetInput {
                signature: ReplicaPayloadSignature {
                    content: ("striped_l0", 0u64),
                    layout: LayoutEquivalence::Spec(latent.clone()),
                    token_shard: ComponentTokenShard::Full,
                    page_stripe: PageStripe { stride: 2, first: 0 },
                    transfer_bytes: 65_536,
                    delivery_domain: DedupDeliveryDomain::DirectDevice,
                },
                local_device_hint: Some(0),
                target: "stripe_r0",
                sources: vec![src(0)],
            },
            DedupTargetInput {
                signature: ReplicaPayloadSignature {
                    content: ("striped_l0", 0u64),
                    layout: LayoutEquivalence::Spec(latent),
                    token_shard: ComponentTokenShard::Full,
                    page_stripe: PageStripe { stride: 2, first: 1 },
                    transfer_bytes: 65_536,
                    delivery_domain: DedupDeliveryDomain::DirectDevice,
                },
                local_device_hint: Some(1),
                target: "stripe_r1",
                sources: vec![src(1)],
            },
        ];
        let plan = plan_remote_replica_dedup(inputs, true).unwrap();
        assert_eq!(plan.stats.total_targets, 6);
        assert_eq!(plan.stats.remote_pulls, 5);
        assert_eq!(plan.stats.local_fanouts, 1);
        assert_eq!(plan.groups[0].primary, "full_r0");
        assert_eq!(plan.groups[0].siblings, vec!["full_r1"]);
    }

    #[test]
    fn staged_and_disabled_policies_preserve_exact_semantics() {
        let latent = kv_layout(&["latent"], 64, 128);
        let mk = |domain| {
            (0..2u32)
                .map(|r| DedupTargetInput {
                    signature: ReplicaPayloadSignature {
                        content: ("l0", 0u64),
                        layout: LayoutEquivalence::Spec(latent.clone()),
                        token_shard: ComponentTokenShard::Full,
                        page_stripe: PageStripe::FULL,
                        transfer_bytes: 4096,
                        delivery_domain: domain,
                    },
                    local_device_hint: Some(r),
                    target: r,
                    sources: vec![src(0)],
                })
                .collect::<Vec<_>>()
        };
        // Staged mode merges into 1 pull + 1 sibling H2D target.
        let staged = plan_remote_replica_dedup(mk(DedupDeliveryDomain::Staged), true).unwrap();
        assert_eq!(staged.stats.remote_pulls, 1);
        assert_eq!(staged.stats.local_fanouts, 1);
        assert_eq!(staged.groups[0].delivery_domain, DedupDeliveryDomain::Staged);

        // Disabled mode preserves all targets as independent pulls.
        let disabled = plan_remote_replica_dedup(mk(DedupDeliveryDomain::DirectDevice), false).unwrap();
        assert_eq!(disabled.stats.remote_pulls, 2);
        assert_eq!(disabled.stats.local_fanouts, 0);
    }
}
