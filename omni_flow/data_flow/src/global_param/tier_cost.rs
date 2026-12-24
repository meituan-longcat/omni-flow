//! Generic 6-tier physical transport cost model (Local/Remote x Device/Host/File),
//! sparse/prefix residency policy enums, online EWMA/congestion calibration,
//! balanced multi-tier/multi-peer source ranking, and profitable prefix cutoff.
use crate::global_param::metadata::redis::PublishedReplica;
use crate::global_param::replicas::ReplicaKey;
use crate::memory::StorageMedium;
use crate::types::{DataFlowError, Result};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc,
};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceTier {
    LocalDevice = 0,
    LocalHost = 1,
    LocalFile = 2,
    RemoteDevice = 3,
    RemoteHost = 4,
    RemoteFile = 5,
}

impl SourceTier {
    pub const COUNT: usize = 6;
    pub const ALL: [Self; Self::COUNT] = [
        Self::LocalDevice,
        Self::LocalHost,
        Self::LocalFile,
        Self::RemoteDevice,
        Self::RemoteHost,
        Self::RemoteFile,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn is_remote(self) -> bool {
        matches!(self, Self::RemoteDevice | Self::RemoteHost | Self::RemoteFile)
    }

    #[inline]
    pub fn from_locality_and_storage(is_local: bool, storage: &StorageMedium) -> Self {
        match (is_local, storage) {
            (true, StorageMedium::Device { .. }) => Self::LocalDevice,
            (true, StorageMedium::Host { .. }) => Self::LocalHost,
            (true, StorageMedium::File { .. }) => Self::LocalFile,
            (false, StorageMedium::Device { .. }) => Self::RemoteDevice,
            (false, StorageMedium::Host { .. }) => Self::RemoteHost,
            (false, StorageMedium::File { .. }) => Self::RemoteFile,
        }
    }
}

/// Media-level constraint sent to remote export servers so fallback resolution
/// (`acquire_offloaded_host_fallback` / `offloaded_fallback_bytes`) never
/// silently downgrades a consumer-approved `RemoteDevice` / `RemoteHost` read
/// into a slow disallowed `RemoteFile` (SSD) read.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AllowedSourceMedia {
    pub device: bool,
    pub host: bool,
    pub file: bool,
}

impl Default for AllowedSourceMedia {
    fn default() -> Self {
        Self::ALL
    }
}

impl AllowedSourceMedia {
    pub const ALL: Self = Self { device: true, host: true, file: true };

    #[inline]
    pub fn is_all(&self) -> bool {
        self.device && self.host && self.file
    }

    #[inline]
    pub fn from_remote_prefix_cost(config: &PrefixCostConfig) -> Self {
        Self {
            device: config.remote_device.enabled,
            host: config.remote_host.enabled,
            file: config.remote_file.enabled,
        }
    }

    #[inline]
    pub fn allows(&self, storage: &StorageMedium) -> bool {
        match storage {
            StorageMedium::Device { .. } => self.device,
            StorageMedium::Host { .. } => self.host,
            StorageMedium::File { .. } => self.file,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolTierRole {
    #[default]
    ColdTier,
    PrimaryL1,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TierEvictionPolicy {
    #[default]
    PrefixTailOnly,
    SparseBackedDemotion,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatchContinuity {
    #[default]
    ContiguousPrefix,
    SelectiveSparse,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyPlacement {
    #[default]
    PromoteToTarget,
    InPlaceLocalHostOrDevice,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TierTransferCost {
    pub enabled: bool,
    pub fixed_overhead_us: f64,
    pub per_mb_us: f64,
    pub min_gain_pages: usize,
}

impl Default for TierTransferCost {
    fn default() -> Self {
        Self {
            enabled: true,
            fixed_overhead_us: 0.0,
            per_mb_us: 0.0,
            min_gain_pages: 0,
        }
    }
}

impl TierTransferCost {
    pub fn validate(&self) -> Result<()> {
        if !self.fixed_overhead_us.is_finite()
            || self.fixed_overhead_us < 0.0
            || !self.per_mb_us.is_finite()
            || self.per_mb_us < 0.0
            || self.min_gain_pages > 65_536
        {
            return Err(DataFlowError::Invalid("tier transfer cost bounds".into()));
        }
        Ok(())
    }

    #[inline]
    pub fn estimate_us(&self, bytes: u64) -> f64 {
        let mib = (bytes as f64) / (1024.0 * 1024.0);
        self.fixed_overhead_us + mib * self.per_mb_us
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RecomputeCostModel {
    pub fixed_overhead_us: f64,
    pub us_per_token: f64,
    pub us_per_ktoken_sq: f64,
}

impl Default for RecomputeCostModel {
    fn default() -> Self {
        Self {
            fixed_overhead_us: 0.0,
            us_per_token: 8.0,
            us_per_ktoken_sq: 120.0,
        }
    }
}

impl RecomputeCostModel {
    pub fn validate(&self) -> Result<()> {
        if !self.fixed_overhead_us.is_finite()
            || self.fixed_overhead_us < 0.0
            || !self.us_per_token.is_finite()
            || self.us_per_token < 0.0
            || !self.us_per_ktoken_sq.is_finite()
            || self.us_per_ktoken_sq < 0.0
        {
            return Err(DataFlowError::Invalid("recompute cost model bounds".into()));
        }
        Ok(())
    }

    #[inline]
    pub fn recompute_us(&self, start_tokens: usize, end_tokens: usize) -> f64 {
        if end_tokens <= start_tokens {
            return 0.0;
        }
        let delta = (end_tokens - start_tokens) as f64;
        let start_f = start_tokens as f64;
        let end_f = end_tokens as f64;
        let quad = (end_f * end_f - start_f * start_f) / (1024.0 * 1024.0);
        self.fixed_overhead_us + delta * self.us_per_token + quad * self.us_per_ktoken_sq
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefixCostProfile {
    #[default]
    Disabled,
    /// Cost-aware tier ranking and profitable prefix cutoff with live runtime
    /// EWMA bandwidth/recompute auto-calibration.
    Auto,
    /// Cost-aware tier ranking and profitable prefix cutoff using static
    /// RoCE/RDMA priors without online auto-calibration.
    StaticRdma,
    /// Auto-calibrated cost gating with higher minimum page gains on cold and
    /// remote tiers so short prefixes avoid remote/SSD fetch overhead.
    Conservative,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct PrefixCostConfig {
    pub enabled: bool,
    pub default_page_tokens: usize,
    /// Optional alignment stride (in logical pages) for profitable prefix cutoff
    /// (e.g. Linear/SWA checkpoint stride or macro-block alignment). `1` allows
    /// cutting at any fine page boundary.
    pub cut_alignment_pages: usize,
    /// When true (or when `OMNI_FLOW_PREFIX_COST_AUTO=1` with `enabled=true`),
    /// automatically calibrates per-tier/per-peer transfer bandwidth & recompute
    /// latency from live runtime observations and balances selection using active
    /// in-flight queue congestion instead of static hardcoded constants alone.
    pub auto_calibrate: bool,
    /// Multiplier on live in-flight queued bytes for congestion-aware load
    /// balancing across Local/Remote tiers and multiple remote peers (`0.0` =
    /// ignore queue depth, `1.0` = full queued-byte serialization delay).
    pub congestion_weight: f64,
    /// Cross-link pipeline overlap penalty when a single prefix fetch spans
    /// independent physical media domains (LocalDevice / LocalHost / LocalFile /
    /// Remote): `0.0` = fully parallel (`max`), `1.0` = strictly serial (`sum`).
    pub parallel_overlap_factor: f64,
    pub local_device: TierTransferCost,
    pub local_host: TierTransferCost,
    pub local_file: TierTransferCost,
    pub remote_device: TierTransferCost,
    pub remote_host: TierTransferCost,
    pub remote_file: TierTransferCost,
    pub recompute: RecomputeCostModel,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct TierTransferCostPatch {
    enabled: Option<bool>,
    fixed_overhead_us: Option<f64>,
    per_mb_us: Option<f64>,
    min_gain_pages: Option<usize>,
}

impl TierTransferCostPatch {
    fn apply(self, target: &mut TierTransferCost) {
        if let Some(v) = self.enabled { target.enabled = v; }
        if let Some(v) = self.fixed_overhead_us { target.fixed_overhead_us = v; }
        if let Some(v) = self.per_mb_us { target.per_mb_us = v; }
        if let Some(v) = self.min_gain_pages { target.min_gain_pages = v; }
    }
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RecomputeCostModelPatch {
    fixed_overhead_us: Option<f64>,
    us_per_token: Option<f64>,
    us_per_ktoken_sq: Option<f64>,
}

impl RecomputeCostModelPatch {
    fn apply(self, target: &mut RecomputeCostModel) {
        if let Some(v) = self.fixed_overhead_us { target.fixed_overhead_us = v; }
        if let Some(v) = self.us_per_token { target.us_per_token = v; }
        if let Some(v) = self.us_per_ktoken_sq { target.us_per_ktoken_sq = v; }
    }
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct PrefixCostConfigWire {
    profile: Option<PrefixCostProfile>,
    enabled: Option<bool>,
    default_page_tokens: Option<usize>,
    cut_alignment_pages: Option<usize>,
    auto_calibrate: Option<bool>,
    congestion_weight: Option<f64>,
    parallel_overlap_factor: Option<f64>,
    local_device: Option<TierTransferCostPatch>,
    local_host: Option<TierTransferCostPatch>,
    local_file: Option<TierTransferCostPatch>,
    remote_device: Option<TierTransferCostPatch>,
    remote_host: Option<TierTransferCostPatch>,
    remote_file: Option<TierTransferCostPatch>,
    recompute: Option<RecomputeCostModelPatch>,
}

impl<'de> Deserialize<'de> for PrefixCostConfig {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let wire = PrefixCostConfigWire::deserialize(deserializer)?;
        let mut cfg = wire.profile.map(Self::from_profile).unwrap_or_default();
        if let Some(v) = wire.enabled { cfg.enabled = v; }
        if let Some(v) = wire.default_page_tokens { cfg.default_page_tokens = v; }
        if let Some(v) = wire.cut_alignment_pages { cfg.cut_alignment_pages = v; }
        if let Some(v) = wire.auto_calibrate { cfg.auto_calibrate = v; }
        if let Some(v) = wire.congestion_weight { cfg.congestion_weight = v; }
        if let Some(v) = wire.parallel_overlap_factor { cfg.parallel_overlap_factor = v; }
        if let Some(p) = wire.local_device { p.apply(&mut cfg.local_device); }
        if let Some(p) = wire.local_host { p.apply(&mut cfg.local_host); }
        if let Some(p) = wire.local_file { p.apply(&mut cfg.local_file); }
        if let Some(p) = wire.remote_device { p.apply(&mut cfg.remote_device); }
        if let Some(p) = wire.remote_host { p.apply(&mut cfg.remote_host); }
        if let Some(p) = wire.remote_file { p.apply(&mut cfg.remote_file); }
        if let Some(p) = wire.recompute { p.apply(&mut cfg.recompute); }
        Ok(cfg)
    }
}

impl Default for PrefixCostConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            default_page_tokens: 64,
            cut_alignment_pages: 1,
            auto_calibrate: false,
            congestion_weight: 1.0,
            parallel_overlap_factor: 0.25,
            local_device: TierTransferCost {
                enabled: true,
                fixed_overhead_us: 5.0,
                per_mb_us: 2.0,
                min_gain_pages: 0,
            },
            local_host: TierTransferCost {
                enabled: true,
                fixed_overhead_us: 40.0,
                per_mb_us: 35.0,
                min_gain_pages: 0,
            },
            local_file: TierTransferCost {
                enabled: true,
                fixed_overhead_us: 350.0,
                per_mb_us: 200.0,
                min_gain_pages: 0,
            },
            remote_device: TierTransferCost {
                enabled: true,
                fixed_overhead_us: 120.0,
                per_mb_us: 45.0,
                min_gain_pages: 0,
            },
            remote_host: TierTransferCost {
                enabled: true,
                fixed_overhead_us: 250.0,
                per_mb_us: 90.0,
                min_gain_pages: 0,
            },
            remote_file: TierTransferCost {
                enabled: true,
                fixed_overhead_us: 800.0,
                per_mb_us: 350.0,
                min_gain_pages: 0,
            },
            recompute: RecomputeCostModel::default(),
        }
    }
}

impl PrefixCostConfig {
    pub fn from_profile(profile: PrefixCostProfile) -> Self {
        match profile {
            PrefixCostProfile::Disabled => Self::default(),
            PrefixCostProfile::Auto => Self {
                enabled: true,
                auto_calibrate: true,
                ..Self::default()
            },
            PrefixCostProfile::StaticRdma => Self {
                enabled: true,
                auto_calibrate: false,
                ..Self::default()
            },
            PrefixCostProfile::Conservative => {
                let mut cfg = Self {
                    enabled: true,
                    auto_calibrate: true,
                    ..Self::default()
                };
                cfg.local_file.min_gain_pages = 2;
                cfg.remote_device.min_gain_pages = 2;
                cfg.remote_host.min_gain_pages = 4;
                cfg.remote_file.min_gain_pages = 8;
                cfg
            }
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.default_page_tokens == 0 || self.default_page_tokens > 65_536 {
            return Err(DataFlowError::Invalid("prefix cost default_page_tokens bounds".into()));
        }
        if self.cut_alignment_pages == 0 || self.cut_alignment_pages > 65_536 {
            return Err(DataFlowError::Invalid("prefix cost cut_alignment_pages bounds".into()));
        }
        if !self.congestion_weight.is_finite() || !(0.0..=16.0).contains(&self.congestion_weight) {
            return Err(DataFlowError::Invalid("prefix cost congestion_weight bounds".into()));
        }
        if !self.parallel_overlap_factor.is_finite()
            || !(0.0..=1.0).contains(&self.parallel_overlap_factor)
        {
            return Err(DataFlowError::Invalid("prefix cost parallel_overlap_factor bounds".into()));
        }
        for tier in SourceTier::ALL {
            self.tier(tier).validate()?;
        }
        self.recompute.validate()
    }

    #[inline]
    pub fn effective_auto_calibrate(&self) -> bool {
        if self.auto_calibrate {
            return true;
        }
        static ENV_AUTO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENV_AUTO.get_or_init(|| {
            matches!(
                std::env::var("OMNI_FLOW_PREFIX_COST_AUTO")
                    .ok()
                    .map(|v| v.trim().to_ascii_lowercase())
                    .as_deref(),
                Some("1" | "true" | "on" | "yes")
            )
        })
    }

    #[inline]
    pub const fn tier(&self, tier: SourceTier) -> &TierTransferCost {
        match tier {
            SourceTier::LocalDevice => &self.local_device,
            SourceTier::LocalHost => &self.local_host,
            SourceTier::LocalFile => &self.local_file,
            SourceTier::RemoteDevice => &self.remote_device,
            SourceTier::RemoteHost => &self.remote_host,
            SourceTier::RemoteFile => &self.remote_file,
        }
    }

    #[inline]
    pub fn is_tier_enabled(&self, tier: SourceTier) -> bool {
        self.tier(tier).enabled
    }

    pub fn should_probe_remote_wave(
        &self,
        first_col: usize,
        total_cols: usize,
        page_tokens: usize,
        tail_partial_tokens: Option<usize>,
        require_complete: bool,
    ) -> bool {
        if !self.enabled || require_complete || first_col >= total_cols {
            return true;
        }
        let remaining_cols = total_cols - first_col;
        let remote_tiers = [
            SourceTier::RemoteDevice,
            SourceTier::RemoteHost,
            SourceTier::RemoteFile,
        ];
        let mut cheapest_fixed = f64::INFINITY;
        let mut any_eligible = false;
        for tier in remote_tiers {
            let cost = self.tier(tier);
            if !cost.enabled {
                continue;
            }
            if cost.min_gain_pages > 0 && remaining_cols < cost.min_gain_pages {
                continue;
            }
            any_eligible = true;
            if cost.fixed_overhead_us < cheapest_fixed {
                cheapest_fixed = cost.fixed_overhead_us;
            }
        }
        if !any_eligible {
            return false;
        }
        let total_tokens = sequence_total_tokens(total_cols, page_tokens, tail_partial_tokens);
        let start_tokens = (first_col * page_tokens).min(total_tokens);
        let max_recompute_savings = self.recompute.recompute_us(start_tokens, total_tokens);
        max_recompute_savings > cheapest_fixed
    }

    pub fn should_probe_remote_wave_with_runtime(
        &self,
        parameter: &str,
        tracker: &RuntimeTierCostTracker,
        first_col: usize,
        total_cols: usize,
        page_tokens: usize,
        tail_partial_tokens: Option<usize>,
        require_complete: bool,
    ) -> bool {
        if !self.enabled || require_complete || first_col >= total_cols {
            return true;
        }
        if !self.effective_auto_calibrate() {
            return self.should_probe_remote_wave(
                first_col,
                total_cols,
                page_tokens,
                tail_partial_tokens,
                require_complete,
            );
        }
        let remaining_cols = total_cols - first_col;
        let remote_tiers = [
            SourceTier::RemoteDevice,
            SourceTier::RemoteHost,
            SourceTier::RemoteFile,
        ];
        let mut cheapest_fixed = f64::INFINITY;
        let mut any_eligible = false;
        for tier in remote_tiers {
            let spec = self.tier(tier);
            if !spec.enabled {
                continue;
            }
            if spec.min_gain_pages > 0 && remaining_cols < spec.min_gain_pages {
                continue;
            }
            any_eligible = true;
            let (fixed_us, _) = tracker.effective_tier_params(self, tier, None);
            if fixed_us < cheapest_fixed {
                cheapest_fixed = fixed_us;
            }
        }
        if !any_eligible {
            return false;
        }
        let total_tokens = sequence_total_tokens(total_cols, page_tokens, tail_partial_tokens);
        let start_tokens = (first_col * page_tokens).min(total_tokens);
        let max_recompute_savings =
            tracker.estimate_recompute_us(self, parameter, start_tokens, total_tokens);
        max_recompute_savings > cheapest_fixed
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct TierRuntimeSnapshot {
    pub fixed_overhead_us: f64,
    pub per_mb_us: f64,
    pub samples: u64,
    pub inflight_bytes: u64,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct ComputeRuntimeSnapshot {
    pub fixed_overhead_us: f64,
    pub us_per_token: f64,
    pub us_per_ktoken_sq: f64,
    pub queue_pressure_multiplier: f64,
    pub samples: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RuntimeCostSnapshot {
    pub metadata_query_us: f64,
    pub tiers: HashMap<String, TierRuntimeSnapshot>,
    pub peers: HashMap<String, TierRuntimeSnapshot>,
    pub compute: HashMap<String, ComputeRuntimeSnapshot>,
}

#[derive(Default)]
struct TierEwma {
    fixed_overhead_us: f64,
    per_mb_us: f64,
    fixed_samples: u64,
    bw_samples: u64,
    last_sampled: Option<Instant>,
}

struct TierSlot {
    inflight_bytes: AtomicU64,
    ewma: Mutex<TierEwma>,
    last_explore_at: Mutex<Option<Instant>>,
}

impl Default for TierSlot {
    fn default() -> Self {
        Self {
            inflight_bytes: AtomicU64::new(0),
            ewma: Mutex::new(TierEwma::default()),
            last_explore_at: Mutex::new(None),
        }
    }
}

struct PeerEntry {
    inflight_bytes: AtomicU64,
    ewma: Mutex<TierEwma>,
}

impl Default for PeerEntry {
    fn default() -> Self {
        Self {
            inflight_bytes: AtomicU64::new(0),
            ewma: Mutex::new(TierEwma::default()),
        }
    }
}

#[derive(Default)]
struct ComputeEwma {
    fixed_overhead_us: f64,
    us_per_token: f64,
    us_per_ktoken_sq: f64,
    /// Exponentially-weighted 1D regression sufficient statistics on
    /// `v = compute_us / delta_tokens = a + (b / 1024) * u_k` where
    /// `u_k = (end + start) / 1024`, ensuring both short-then-long and
    /// long-then-short arrival orders cleanly separate linear vs quadratic cost.
    reg_sw: f64,
    reg_su: f64,
    reg_su2: f64,
    reg_sv: f64,
    reg_suv: f64,
    /// Empirically measured queuing amplification ratio (`observed_ttft / unloaded_baseline`),
    /// updated directly when `active_inflight > 1` and decayed gently toward `1.0` when idle.
    pressure_multiplier: f64,
    baseline_samples: u64,
    total_samples: u64,
}

/// Lock-free-inflight, EWMA-calibrated runtime cost tracker shared across all
/// models and accelerator backends (GPU / NPU). Tracks:
/// 1. Empirical per-tier (`LocalDevice..RemoteFile`) and per-peer transfer rates.
/// 2. Live in-flight byte backlogs per tier and per remote peer for automatic
///    congestion-balanced routing across CPU / SSD / Remote Device / CPU / SSD.
/// 3. Empirical per-parameter prefill compute latency & queue pressure for
///    automatic compute-vs-fetch prefix cutoff decisions.
pub struct RuntimeTierCostTracker {
    tiers: [TierSlot; SourceTier::COUNT],
    peers: RwLock<HashMap<String, Arc<PeerEntry>, ahash::RandomState>>,
    compute: RwLock<HashMap<String, Mutex<ComputeEwma>, ahash::RandomState>>,
    metadata_query_us: Mutex<(f64, u64)>,
    file_probe_done: AtomicBool,
}

impl Default for RuntimeTierCostTracker {
    fn default() -> Self {
        Self {
            tiers: std::array::from_fn(|_| TierSlot::default()),
            peers: RwLock::new(HashMap::with_hasher(ahash::RandomState::new())),
            compute: RwLock::new(HashMap::with_hasher(ahash::RandomState::new())),
            metadata_query_us: Mutex::new((250.0, 0)),
            file_probe_done: AtomicBool::new(false),
        }
    }
}

pub struct InflightTransferGuard {
    tracker: Arc<RuntimeTierCostTracker>,
    tier: SourceTier,
    peer: Option<(String, Arc<PeerEntry>)>,
    bytes: u64,
    started: Instant,
    completed_ok: bool,
}

impl InflightTransferGuard {
    #[inline]
    pub fn mark_completed(&mut self) {
        self.completed_ok = true;
    }
}

impl Drop for InflightTransferGuard {
    fn drop(&mut self) {
        self.tracker.tiers[self.tier.index()]
            .inflight_bytes
            .fetch_sub(self.bytes, Ordering::AcqRel);
        if let Some((_, ref peer_entry)) = self.peer {
            peer_entry
                .inflight_bytes
                .fetch_sub(self.bytes, Ordering::AcqRel);
        }
        if self.completed_ok && self.bytes > 0 {
            let elapsed_us = self.started.elapsed().as_secs_f64() * 1_000_000.0;
            let peer_ref = self.peer.as_ref().map(|(name, _)| name.as_str());
            self.tracker
                .record_transfer_sample(self.tier, peer_ref, self.bytes, elapsed_us);
        }
    }
}

impl RuntimeTierCostTracker {
    const MAX_PEERS: usize = 512;
    const MAX_COMPUTE_PARAMS: usize = 256;
    const BW_SAMPLE_MIN_BYTES: u64 = 256 * 1024;
    const EWMA_ALPHA: f64 = 0.2;
    const MIN_CALIBRATION_SAMPLES: u64 = 2;
    const STALE_EXPLORE_AFTER: Duration = Duration::from_secs(30);
    const EXPLORE_COOLDOWN: Duration = Duration::from_secs(5);
    const EXPLORE_DISCOUNT: f64 = 0.85;

    /// Record observed Redis/metadata lookup wall latency in microseconds so
    /// remote-vs-local decisions account for real control-plane RTT.
    pub fn record_metadata_query_us(&self, elapsed_us: f64) {
        if !elapsed_us.is_finite() || elapsed_us <= 0.0 {
            return;
        }
        let clamped = elapsed_us.clamp(10.0, 50_000.0);
        let mut guard = self.metadata_query_us.lock();
        guard.1 = guard.1.saturating_add(1);
        let alpha = if guard.1 <= 4 {
            1.0 / (guard.1 as f64)
        } else {
            Self::EWMA_ALPHA
        };
        guard.0 = if guard.1 == 1 {
            clamped
        } else {
            guard.0 * (1.0 - alpha) + clamped * alpha
        };
    }

    #[inline]
    pub fn metadata_query_us(&self) -> f64 {
        self.metadata_query_us.lock().0
    }

    fn peer_entry(&self, peer: &str) -> Arc<PeerEntry> {
        if let Some(entry) = self.peers.read().get(peer) {
            return entry.clone();
        }
        let mut guard = self.peers.write();
        if let Some(entry) = guard.get(peer) {
            return entry.clone();
        }
        if guard.len() >= Self::MAX_PEERS {
            guard.retain(|_, entry| entry.inflight_bytes.load(Ordering::Acquire) > 0);
            if guard.len() >= Self::MAX_PEERS {
                return Arc::new(PeerEntry::default());
            }
        }
        let created = Arc::new(PeerEntry::default());
        guard.insert(peer.to_owned(), created.clone());
        created
    }

    pub fn begin_transfer(
        self: &Arc<Self>,
        tier: SourceTier,
        peer: Option<&str>,
        bytes: u64,
    ) -> InflightTransferGuard {
        self.tiers[tier.index()]
            .inflight_bytes
            .fetch_add(bytes, Ordering::AcqRel);
        let peer_handle = peer.filter(|p| !p.is_empty()).map(|p| {
            let entry = self.peer_entry(p);
            entry.inflight_bytes.fetch_add(bytes, Ordering::AcqRel);
            (p.to_owned(), entry)
        });
        InflightTransferGuard {
            tracker: self.clone(),
            tier,
            peer: peer_handle,
            bytes,
            started: Instant::now(),
            completed_ok: false,
        }
    }

    fn update_ewma(ewma: &mut TierEwma, bytes: u64, elapsed_us: f64) {
        if bytes == 0 || !elapsed_us.is_finite() || elapsed_us <= 0.0 {
            return;
        }
        ewma.last_sampled = Some(Instant::now());
        if bytes >= Self::BW_SAMPLE_MIN_BYTES {
            let mib = (bytes as f64) / (1024.0 * 1024.0);
            let fixed_prior = if ewma.fixed_samples > 0 {
                ewma.fixed_overhead_us
            } else {
                0.0
            };
            let payload_us = (elapsed_us - fixed_prior).max(elapsed_us * 0.5);
            let obs_per_mb = (payload_us / mib).clamp(0.1, 100_000.0);
            ewma.bw_samples = ewma.bw_samples.saturating_add(1);
            let alpha = if ewma.bw_samples <= 4 {
                1.0 / (ewma.bw_samples as f64)
            } else {
                Self::EWMA_ALPHA
            };
            ewma.per_mb_us = if ewma.bw_samples == 1 {
                obs_per_mb
            } else {
                ewma.per_mb_us * (1.0 - alpha) + obs_per_mb * alpha
            };
        } else {
            let obs_fixed = elapsed_us.clamp(1.0, 50_000.0);
            ewma.fixed_samples = ewma.fixed_samples.saturating_add(1);
            let alpha = if ewma.fixed_samples <= 4 {
                1.0 / (ewma.fixed_samples as f64)
            } else {
                Self::EWMA_ALPHA
            };
            ewma.fixed_overhead_us = if ewma.fixed_samples == 1 {
                obs_fixed
            } else {
                ewma.fixed_overhead_us * (1.0 - alpha) + obs_fixed * alpha
            };
        }
    }

    pub fn record_transfer_sample(
        &self,
        tier: SourceTier,
        peer: Option<&str>,
        bytes: u64,
        elapsed_us: f64,
    ) {
        if bytes == 0 || !elapsed_us.is_finite() || elapsed_us <= 0.0 {
            return;
        }
        {
            let mut guard = self.tiers[tier.index()].ewma.lock();
            Self::update_ewma(&mut guard, bytes, elapsed_us);
        }
        if let Some(endpoint) = peer.filter(|p| !p.is_empty()) {
            let entry = self.peer_entry(endpoint);
            let mut guard = entry.ewma.lock();
            Self::update_ewma(&mut guard, bytes, elapsed_us);
        }
    }

    /// Hardware-agnostic 1-shot startup micro-probe for a local file tier
    /// directory: writes and reads one 4 MiB 4K-aligned temp file via `O_DIRECT`
    /// (falling back to buffered if unsupported), auto-unlinks immediately, and
    /// seeds `LocalFile` EWMA with this host's real disk throughput before
    /// request #1 (< 3 ms on NVMe). Safe no-op if already calibrated.
    #[inline]
    pub fn needs_file_probe(&self) -> bool {
        !self.file_probe_done.load(Ordering::Acquire)
    }

    pub fn calibrate_local_file_probe(&self, directory: &Path) -> bool {
        if self.file_probe_done.swap(true, Ordering::AcqRel) {
            return false;
        }
        const PROBE_BYTES: usize = 4 * 1024 * 1024;
        const ALIGN: usize = 4096;
        let Ok(file) = tempfile::tempfile_in(directory) else {
            return false;
        };
        if file.set_len(PROBE_BYTES as u64).is_err() {
            return false;
        }
        let _ = unsafe { libc::posix_fallocate(file.as_raw_fd(), 0, PROBE_BYTES as libc::off_t) };
        let proc_path = format!("/proc/self/fd/{}", file.as_raw_fd());
        let direct = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_DIRECT)
            .open(&proc_path)
            .ok();
        let fd = direct.as_ref().map_or(file.as_raw_fd(), AsRawFd::as_raw_fd);
        let Ok(layout) = std::alloc::Layout::from_size_align(PROBE_BYTES, ALIGN) else {
            return false;
        };
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return false;
        }
        let ok = (|| {
            let mut off = 0usize;
            while off < PROBE_BYTES {
                let n = unsafe {
                    libc::pwrite(
                        fd,
                        ptr.add(off).cast(),
                        PROBE_BYTES - off,
                        off as libc::off_t,
                    )
                };
                if n <= 0 {
                    return false;
                }
                off += n as usize;
            }
            let started = Instant::now();
            let mut roff = 0usize;
            while roff < PROBE_BYTES {
                let n = unsafe {
                    libc::pread(
                        fd,
                        ptr.add(roff).cast(),
                        PROBE_BYTES - roff,
                        roff as libc::off_t,
                    )
                };
                if n <= 0 {
                    return false;
                }
                roff += n as usize;
            }
            let read_us = started.elapsed().as_secs_f64() * 1_000_000.0;
            // Seed twice so LocalFile meets MIN_CALIBRATION_SAMPLES immediately.
            self.record_transfer_sample(SourceTier::LocalFile, None, PROBE_BYTES as u64, read_us);
            self.record_transfer_sample(SourceTier::LocalFile, None, PROBE_BYTES as u64, read_us);
            true
        })();
        unsafe { std::alloc::dealloc(ptr, layout); }
        ok
    }

    /// Record an observed prefill forward execution for a parameter so the
    /// compute-vs-fetch cutoff self-calibrates to the actual model & hardware,
    /// separating unloaded compute slope (`active_inflight <= 1`) from empirical
    /// concurrency queuing pressure (`active_inflight > 1`).
    pub fn record_compute_observation(
        &self,
        parameter: &str,
        prefix_tokens: usize,
        extend_tokens: usize,
        compute_us: f64,
        active_inflight: usize,
    ) {
        if parameter.is_empty()
            || extend_tokens == 0
            || !compute_us.is_finite()
            || compute_us <= 0.0
        {
            return;
        }
        let start_f = prefix_tokens as f64;
        let end_f = (prefix_tokens.saturating_add(extend_tokens)) as f64;
        let delta_f = extend_tokens as f64;
        let quad = ((end_f * end_f - start_f * start_f) / (1024.0 * 1024.0)).max(0.0);
        let obs_linear = (compute_us / delta_f).clamp(0.1, 200_000.0);

        let mut guard = self.compute.write();
        if !guard.contains_key(parameter) && guard.len() >= Self::MAX_COMPUTE_PARAMS {
            return;
        }
        let slot = guard
            .entry(parameter.to_owned())
            .or_insert_with(|| Mutex::new(ComputeEwma::default()));
        let mut stats = slot.lock();
        stats.total_samples = stats.total_samples.saturating_add(1);
        if stats.pressure_multiplier < 1.0 {
            stats.pressure_multiplier = 1.0;
        }
        let is_unloaded = active_inflight <= 1 || stats.baseline_samples < Self::MIN_CALIBRATION_SAMPLES;
        if is_unloaded {
            stats.baseline_samples = stats.baseline_samples.saturating_add(1);
            // Exponentially weighted online linear regression on
            // `v = compute_us / delta_f = us_per_token + (us_per_ktoken_sq / 1024) * u_k`
            // with `u_k = (end_f + start_f) / 1024.0`. Works identically whether
            // short or long prompts arrive first without locking `us_per_ktoken_sq` at 0.
            const REG_FORGET: f64 = 0.90;
            let u_k = (end_f + start_f) / 1024.0;
            stats.reg_sw = stats.reg_sw * REG_FORGET + 1.0;
            stats.reg_su = stats.reg_su * REG_FORGET + u_k;
            stats.reg_su2 = stats.reg_su2 * REG_FORGET + u_k * u_k;
            stats.reg_sv = stats.reg_sv * REG_FORGET + obs_linear;
            stats.reg_suv = stats.reg_suv * REG_FORGET + u_k * obs_linear;
            stats.fixed_overhead_us = 0.0;
            let var_u = stats.reg_sw * stats.reg_su2 - stats.reg_su * stats.reg_su;
            if stats.baseline_samples >= 2 && var_u > 1e-2 * stats.reg_sw * stats.reg_sw {
                let slope_k = ((stats.reg_sw * stats.reg_suv - stats.reg_su * stats.reg_sv) / var_u).max(0.0);
                let est_quad = (slope_k * 1024.0).clamp(0.0, 500_000.0);
                let clamped_slope_k = est_quad / 1024.0;
                let est_linear = ((stats.reg_sv - clamped_slope_k * stats.reg_su) / stats.reg_sw)
                    .clamp(0.1, 200_000.0);
                stats.us_per_ktoken_sq = est_quad;
                stats.us_per_token = est_linear;
            } else {
                stats.us_per_token = (stats.reg_sv / stats.reg_sw).clamp(0.1, 200_000.0);
                stats.us_per_ktoken_sq = 0.0;
            }
            // Gently decay pressure multiplier back toward 1.0 while unloaded.
            if active_inflight <= 1 {
                stats.pressure_multiplier =
                    (stats.pressure_multiplier * (1.0 - Self::EWMA_ALPHA) + Self::EWMA_ALPHA)
                        .clamp(1.0, 6.0);
            }
        } else {
            // Empirically measure queuing amplification directly against baseline.
            let baseline = (stats.fixed_overhead_us
                + delta_f * stats.us_per_token
                + quad * stats.us_per_ktoken_sq)
                .max(1.0);
            let obs_ratio = (compute_us / baseline).clamp(1.0, 6.0);
            stats.pressure_multiplier = stats.pressure_multiplier * (1.0 - Self::EWMA_ALPHA)
                + obs_ratio * Self::EWMA_ALPHA;
        }
    }

    #[inline]
    pub fn tier_inflight_bytes(&self, tier: SourceTier) -> u64 {
        self.tiers[tier.index()].inflight_bytes.load(Ordering::Acquire)
    }

    #[inline]
    pub fn peer_inflight_bytes(&self, peer: &str) -> u64 {
        self.peers
            .read()
            .get(peer)
            .map_or(0, |entry| entry.inflight_bytes.load(Ordering::Acquire))
    }

    pub fn effective_tier_params(
        &self,
        config: &PrefixCostConfig,
        tier: SourceTier,
        peer: Option<&str>,
    ) -> (f64, f64) {
        let spec = config.tier(tier);
        if !config.effective_auto_calibrate() {
            return (spec.fixed_overhead_us, spec.per_mb_us);
        }
        let (mut fixed_us, mut per_mb_us) = {
            let guard = self.tiers[tier.index()].ewma.lock();
            let fixed = if guard.fixed_samples >= Self::MIN_CALIBRATION_SAMPLES {
                guard.fixed_overhead_us
            } else {
                spec.fixed_overhead_us
            };
            let per_mb = if guard.bw_samples >= Self::MIN_CALIBRATION_SAMPLES {
                guard.per_mb_us
            } else {
                spec.per_mb_us
            };
            (fixed, per_mb)
        };
        if tier.is_remote() {
            if let Some(endpoint) = peer.filter(|p| !p.is_empty()) {
                if let Some(entry) = self.peers.read().get(endpoint) {
                    let guard = entry.ewma.lock();
                    if guard.bw_samples >= Self::MIN_CALIBRATION_SAMPLES {
                        per_mb_us = guard.per_mb_us;
                    }
                    if guard.fixed_samples >= Self::MIN_CALIBRATION_SAMPLES {
                        fixed_us = guard.fixed_overhead_us;
                    }
                }
            }
        }
        (fixed_us, per_mb_us)
    }

    /// Expected completion time in microseconds for fetching `bytes` from
    /// `(tier, peer)`, combining calibrated transfer rate with live queue backlog.
    pub fn estimate_fetch_completion_us(
        &self,
        config: &PrefixCostConfig,
        tier: SourceTier,
        peer: Option<&str>,
        bytes: u64,
    ) -> f64 {
        let (fixed_us, per_mb_us) = self.effective_tier_params(config, tier, peer);
        let congestion_bytes = if config.congestion_weight > 0.0 {
            let tier_q = self.tier_inflight_bytes(tier);
            let effective_q = if tier.is_remote() {
                if let Some(p) = peer.filter(|s| !s.is_empty()) {
                    let peer_q = self.peer_inflight_bytes(p);
                    let other_peers_q = tier_q.saturating_sub(peer_q);
                    // Full remote peer TX serialization + partial local NIC RX sharing.
                    (peer_q as f64) + 0.25 * (other_peers_q as f64)
                } else {
                    tier_q as f64
                }
            } else {
                tier_q as f64
            };
            effective_q * config.congestion_weight
        } else {
            0.0
        };
        let effective_mib = ((bytes as f64) + congestion_bytes) / (1024.0 * 1024.0);
        fixed_us + effective_mib * per_mb_us
    }

    /// Claim at most ONE enabled stale/unmeasured tier per discovery wave for
    /// consistent wave-level exploration (`0.85x` discount across the entire
    /// prefix wave so real transfers clear `>= 256 KiB` bandwidth sampling).
    pub fn claim_wave_explore_tier(&self, config: &PrefixCostConfig) -> Option<SourceTier> {
        if !config.effective_auto_calibrate() {
            return None;
        }
        let now = Instant::now();
        for tier in SourceTier::ALL {
            if !config.is_tier_enabled(tier) {
                continue;
            }
            let is_stale_or_unmeasured = {
                let guard = self.tiers[tier.index()].ewma.lock();
                guard.bw_samples == 0
                    || guard
                        .last_sampled
                        .is_none_or(|ts| ts.elapsed() >= Self::STALE_EXPLORE_AFTER)
            };
            if !is_stale_or_unmeasured {
                continue;
            }
            let mut explore_gate = self.tiers[tier.index()].last_explore_at.lock();
            if explore_gate
                .is_none_or(|last| now.saturating_duration_since(last) >= Self::EXPLORE_COOLDOWN)
            {
                *explore_gate = Some(now);
                return Some(tier);
            }
        }
        None
    }

    /// Pure read-only ranking estimate (safe inside `sort_by_key` with zero
    /// side effects). Applies the wave-level exploration discount (`0.85x`) when
    /// `explore_tier == Some(tier)` and `auto_calibrate` is active.
    pub fn estimate_fetch_for_ranking_us(
        &self,
        config: &PrefixCostConfig,
        tier: SourceTier,
        peer: Option<&str>,
        bytes: u64,
        explore_tier: Option<SourceTier>,
    ) -> f64 {
        let base = self.estimate_fetch_completion_us(config, tier, peer, bytes);
        if config.effective_auto_calibrate() && explore_tier == Some(tier) {
            base * Self::EXPLORE_DISCOUNT
        } else {
            base
        }
    }

    /// Decide whether a page that already exists on a local cold tier
    /// (`LocalFile` or congested `LocalHost`) should STILL consider remote
    /// candidates (`RemoteDevice` / `RemoteHost` / `RemoteFile`) instead of
    /// short-circuiting locally.
    pub fn should_consider_remote_over_local(
        &self,
        config: &PrefixCostConfig,
        local_tier: SourceTier,
        bytes: u64,
    ) -> bool {
        if !config.enabled || !config.effective_auto_calibrate() || local_tier == SourceTier::LocalDevice {
            return false;
        }
        let local_est = self.estimate_fetch_completion_us(config, local_tier, None, bytes);
        let lookup_us = self.metadata_query_us();
        let mut best_remote = f64::INFINITY;
        for tier in [SourceTier::RemoteDevice, SourceTier::RemoteHost, SourceTier::RemoteFile] {
            if !config.is_tier_enabled(tier) {
                continue;
            }
            let est = self.estimate_fetch_completion_us(config, tier, None, bytes);
            if est < best_remote {
                best_remote = est;
            }
        }
        best_remote.is_finite() && (best_remote + lookup_us) < local_est
    }

    pub fn estimate_recompute_us(
        &self,
        config: &PrefixCostConfig,
        parameter: &str,
        start_tokens: usize,
        end_tokens: usize,
    ) -> f64 {
        if end_tokens <= start_tokens {
            return 0.0;
        }
        if !config.effective_auto_calibrate() {
            return config.recompute.recompute_us(start_tokens, end_tokens);
        }
        let guard = self.compute.read();
        let Some(slot) = guard.get(parameter) else {
            return config.recompute.recompute_us(start_tokens, end_tokens);
        };
        let stats = slot.lock();
        if stats.baseline_samples < Self::MIN_CALIBRATION_SAMPLES {
            return config.recompute.recompute_us(start_tokens, end_tokens);
        }
        let model = RecomputeCostModel {
            fixed_overhead_us: stats.fixed_overhead_us.max(config.recompute.fixed_overhead_us),
            us_per_token: stats.us_per_token,
            us_per_ktoken_sq: stats.us_per_ktoken_sq,
        };
        let pressure_mult = stats.pressure_multiplier.clamp(1.0, 6.0);
        model.recompute_us(start_tokens, end_tokens) * pressure_mult
    }

    pub fn snapshot(&self, config: &PrefixCostConfig) -> RuntimeCostSnapshot {
        let mut tiers = HashMap::new();
        for tier in SourceTier::ALL {
            let (fixed_overhead_us, per_mb_us) = self.effective_tier_params(config, tier, None);
            let samples = {
                let g = self.tiers[tier.index()].ewma.lock();
                g.bw_samples.saturating_add(g.fixed_samples)
            };
            tiers.insert(
                format!("{tier:?}"),
                TierRuntimeSnapshot {
                    fixed_overhead_us,
                    per_mb_us,
                    samples,
                    inflight_bytes: self.tier_inflight_bytes(tier),
                },
            );
        }
        let mut peers = HashMap::new();
        for (endpoint, entry) in self.peers.read().iter() {
            let g = entry.ewma.lock();
            peers.insert(
                endpoint.clone(),
                TierRuntimeSnapshot {
                    fixed_overhead_us: g.fixed_overhead_us,
                    per_mb_us: g.per_mb_us,
                    samples: g.bw_samples.saturating_add(g.fixed_samples),
                    inflight_bytes: entry.inflight_bytes.load(Ordering::Acquire),
                },
            );
        }
        let mut compute = HashMap::new();
        for (param, slot) in self.compute.read().iter() {
            let g = slot.lock();
            compute.insert(
                param.clone(),
                ComputeRuntimeSnapshot {
                    fixed_overhead_us: g.fixed_overhead_us,
                    us_per_token: g.us_per_token,
                    us_per_ktoken_sq: g.us_per_ktoken_sq,
                    queue_pressure_multiplier: g.pressure_multiplier.clamp(1.0, 6.0),
                    samples: g.total_samples,
                },
            );
        }
        RuntimeCostSnapshot {
            metadata_query_us: self.metadata_query_us(),
            tiers,
            peers,
            compute,
        }
    }
}

#[inline]
pub fn sequence_total_tokens(
    total_cols: usize,
    page_tokens: usize,
    tail_partial_tokens: Option<usize>,
) -> usize {
    if total_cols == 0 {
        return 0;
    }
    match tail_partial_tokens {
        Some(valid) if valid > 0 && valid < page_tokens => {
            (total_cols - 1).saturating_mul(page_tokens).saturating_add(valid)
        }
        _ => total_cols.saturating_mul(page_tokens),
    }
}

pub fn compute_profitable_prefix_cutoff<F>(
    config: &PrefixCostConfig,
    column_transfers: &[Vec<(SourceTier, u64)>],
    total_cols: usize,
    page_tokens: usize,
    tail_partial_tokens: Option<usize>,
    require_complete: bool,
    allowed_cut: F,
) -> usize
where
    F: Fn(usize) -> bool,
{
    let matched_cols = column_transfers.len();
    if !config.enabled || require_complete || matched_cols == 0 {
        return matched_cols;
    }
    let total_tokens =
        sequence_total_tokens(total_cols.max(matched_cols), page_tokens, tail_partial_tokens);
    let mut tier_bytes = [0u64; SourceTier::COUNT];
    let mut tier_cols = [0usize; SourceTier::COUNT];
    let mut best_prefix = 0usize;
    let mut best_total_us = config.recompute.recompute_us(0, total_tokens);

    for prefix_len in 1..=matched_cols {
        let mut touched = [false; SourceTier::COUNT];
        let mut disabled_hit = false;
        for &(tier, bytes) in &column_transfers[prefix_len - 1] {
            if !config.is_tier_enabled(tier) {
                disabled_hit = true;
            }
            let idx = tier.index();
            tier_bytes[idx] = tier_bytes[idx].saturating_add(bytes);
            touched[idx] = true;
        }
        if disabled_hit {
            break;
        }
        for idx in 0..SourceTier::COUNT {
            if touched[idx] {
                tier_cols[idx] += 1;
            }
        }
        if !allowed_cut(prefix_len) {
            continue;
        }
        let mut valid_gain = true;
        let mut upload_us = 0.0;
        for tier in SourceTier::ALL {
            let idx = tier.index();
            if tier_cols[idx] == 0 {
                continue;
            }
            let spec = config.tier(tier);
            if spec.min_gain_pages > 0 && tier_cols[idx] < spec.min_gain_pages {
                valid_gain = false;
                break;
            }
            upload_us += spec.estimate_us(tier_bytes[idx]);
        }
        if !valid_gain {
            continue;
        }
        let covered_tokens = if prefix_len == total_cols {
            total_tokens
        } else {
            (prefix_len * page_tokens).min(total_tokens)
        };
        let recompute_us = config.recompute.recompute_us(covered_tokens, total_tokens);
        let total_us = upload_us + recompute_us;
        if total_us <= best_total_us {
            best_total_us = total_us;
            best_prefix = prefix_len;
        }
    }
    best_prefix
}

/// Pipeline- and runtime-calibrated version of `compute_profitable_prefix_cutoff`.
///
/// When `config.effective_auto_calibrate()` is false, delegates strictly to the
/// deterministic static `compute_profitable_prefix_cutoff`. When enabled, uses
/// live calibrated transfer rates, active in-flight queue backlogs, parallel
/// physical link domains (`LocalDevice` / `LocalHost` / `LocalFile` / `Remote`),
/// and online-calibrated recompute cost with compute queue pressure.
#[allow(clippy::too_many_arguments)]
pub fn compute_profitable_prefix_cutoff_with_runtime<F>(
    config: &PrefixCostConfig,
    parameter: &str,
    tracker: &RuntimeTierCostTracker,
    column_transfers: &[Vec<(SourceTier, u64)>],
    total_cols: usize,
    page_tokens: usize,
    tail_partial_tokens: Option<usize>,
    require_complete: bool,
    allowed_cut: F,
) -> usize
where
    F: Fn(usize) -> bool,
{
    let matched_cols = column_transfers.len();
    if !config.enabled || require_complete || matched_cols == 0 {
        return matched_cols;
    }
    if !config.effective_auto_calibrate() {
        return compute_profitable_prefix_cutoff(
            config,
            column_transfers,
            total_cols,
            page_tokens,
            tail_partial_tokens,
            require_complete,
            allowed_cut,
        );
    }
    let total_tokens =
        sequence_total_tokens(total_cols.max(matched_cols), page_tokens, tail_partial_tokens);
    let mut tier_bytes = [0u64; SourceTier::COUNT];
    let mut tier_cols = [0usize; SourceTier::COUNT];
    let mut best_prefix = 0usize;
    let mut best_total_us = tracker.estimate_recompute_us(config, parameter, 0, total_tokens);

    for prefix_len in 1..=matched_cols {
        let mut touched = [false; SourceTier::COUNT];
        let mut disabled_hit = false;
        for &(tier, bytes) in &column_transfers[prefix_len - 1] {
            if !config.is_tier_enabled(tier) {
                disabled_hit = true;
            }
            let idx = tier.index();
            tier_bytes[idx] = tier_bytes[idx].saturating_add(bytes);
            touched[idx] = true;
        }
        if disabled_hit {
            break;
        }
        for idx in 0..SourceTier::COUNT {
            if touched[idx] {
                tier_cols[idx] += 1;
            }
        }
        if !allowed_cut(prefix_len) {
            continue;
        }
        let mut valid_gain = true;
        // Group by independent physical hardware bottleneck domain:
        // 0 = LocalDevice (NVLink/HBM/HCCS), 1 = LocalHost (PCIe DMA),
        // 2 = LocalFile (NVMe), 3 = Remote (NIC RX across RemoteDevice/Host/File).
        let mut domain_us = [0.0f64; 4];
        for tier in SourceTier::ALL {
            let idx = tier.index();
            if tier_cols[idx] == 0 {
                continue;
            }
            let spec = config.tier(tier);
            if spec.min_gain_pages > 0 && tier_cols[idx] < spec.min_gain_pages {
                valid_gain = false;
                break;
            }
            let est = tracker.estimate_fetch_completion_us(config, tier, None, tier_bytes[idx]);
            let domain = match tier {
                SourceTier::LocalDevice => 0,
                SourceTier::LocalHost => 1,
                SourceTier::LocalFile => 2,
                SourceTier::RemoteDevice | SourceTier::RemoteHost | SourceTier::RemoteFile => 3,
            };
            domain_us[domain] += est;
        }
        if !valid_gain {
            continue;
        }
        let max_domain = domain_us.iter().copied().fold(0.0f64, f64::max);
        let sum_domain: f64 = domain_us.iter().sum();
        let upload_us =
            max_domain + config.parallel_overlap_factor * (sum_domain - max_domain).max(0.0);
        let covered_tokens = if prefix_len == total_cols {
            total_tokens
        } else {
            (prefix_len * page_tokens).min(total_tokens)
        };
        let recompute_us =
            tracker.estimate_recompute_us(config, parameter, covered_tokens, total_tokens);
        let total_us = upload_us + recompute_us;
        if total_us <= best_total_us {
            best_total_us = total_us;
            best_prefix = prefix_len;
        }
    }
    best_prefix
}

#[derive(Default)]
pub struct SourceDescriptorCache {
    storage_by_id: RwLock<HashMap<Arc<str>, StorageMedium, ahash::RandomState>>,
}

impl SourceDescriptorCache {
    const MAX_ENTRIES: usize = 4096;

    pub fn classify(&self, descriptor: &PublishedReplica, target: &ReplicaKey) -> SourceTier {
        let is_local = descriptor.provider == target.location.endpoint
            && descriptor.epoch == target.location.epoch.to_string();
        if let Some(storage) = self.storage_by_id.read().get(&descriptor.id) {
            return SourceTier::from_locality_and_storage(is_local, storage);
        }
        let decoded = descriptor.replica_key().ok().map(|rk| rk.location.storage);
        if let Some(storage) = decoded {
            let tier = SourceTier::from_locality_and_storage(is_local, &storage);
            let mut guard = self.storage_by_id.write();
            if guard.len() >= Self::MAX_ENTRIES {
                guard.clear();
            }
            guard.insert(descriptor.id.clone(), storage);
            return tier;
        }
        if is_local {
            SourceTier::LocalHost
        } else {
            SourceTier::RemoteHost
        }
    }

    pub fn rank_key(
        &self,
        descriptor: &PublishedReplica,
        target: &ReplicaKey,
        config: &PrefixCostConfig,
    ) -> (bool, u64, SourceTier) {
        let tier = self.classify(descriptor, target);
        let spec = config.tier(tier);
        let bytes = descriptor.bytes.parse::<u64>().unwrap_or(0);
        let us = spec.estimate_us(bytes);
        let scaled = if us.is_finite() && us >= 0.0 {
            (us * 1000.0).min(u64::MAX as f64) as u64
        } else {
            u64::MAX
        };
        (!spec.enabled, scaled, tier)
    }

    pub fn rank_key_with_runtime(
        &self,
        descriptor: &PublishedReplica,
        target: &ReplicaKey,
        config: &PrefixCostConfig,
        tracker: &RuntimeTierCostTracker,
    ) -> (bool, u64, SourceTier) {
        self.rank_key_with_runtime_and_explore(descriptor, target, config, tracker, None)
    }

    pub fn rank_key_with_runtime_and_explore(
        &self,
        descriptor: &PublishedReplica,
        target: &ReplicaKey,
        config: &PrefixCostConfig,
        tracker: &RuntimeTierCostTracker,
        explore_tier: Option<SourceTier>,
    ) -> (bool, u64, SourceTier) {
        self.rank_key_with_runtime_and_explore_bytes(
            descriptor,
            target,
            config,
            tracker,
            explore_tier,
            None,
        )
    }

    pub fn rank_key_with_runtime_and_explore_bytes(
        &self,
        descriptor: &PublishedReplica,
        target: &ReplicaKey,
        config: &PrefixCostConfig,
        tracker: &RuntimeTierCostTracker,
        explore_tier: Option<SourceTier>,
        target_bytes_override: Option<u64>,
    ) -> (bool, u64, SourceTier) {
        let tier = self.classify(descriptor, target);
        let spec = config.tier(tier);
        let desc_bytes = descriptor.bytes.parse::<u64>().unwrap_or(0);
        let bytes = target_bytes_override
            .map(|target_bytes| target_bytes.max(desc_bytes))
            .unwrap_or(desc_bytes);
        let peer = tier.is_remote().then_some(descriptor.provider.as_str());
        let us = if config.effective_auto_calibrate() || config.congestion_weight > 0.0 {
            tracker.estimate_fetch_for_ranking_us(config, tier, peer, bytes, explore_tier)
        } else {
            spec.estimate_us(bytes)
        };
        let scaled = if us.is_finite() && us >= 0.0 {
            (us * 1000.0).min(u64::MAX as f64) as u64
        } else {
            u64::MAX
        };
        (!spec.enabled, scaled, tier)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::Location;

    fn mk_replica(
        endpoint: &str,
        epoch: u64,
        pool: &str,
        storage: StorageMedium,
        bytes: u64,
    ) -> PublishedReplica {
        let key = ReplicaKey {
            layout: "full".into(),
            location: Location {
                endpoint: endpoint.into(),
                epoch,
                pool: pool.into(),
                storage,
            },
        };
        PublishedReplica {
            id: PublishedReplica::id_for(&key).unwrap(),
            provider: endpoint.into(),
            epoch: epoch.to_string(),
            layout: "full".into(),
            generation: "1".into(),
            slot: "0".into(),
            bytes: bytes.to_string(),
            state: "ready".into(),
        }
    }

    #[test]
    fn six_tier_classification_and_cost_ranking_distinguish_all_local_and_remote_media() {
        let cache = SourceDescriptorCache::default();
        let target = ReplicaKey {
            layout: "full".into(),
            location: Location {
                endpoint: "node-a:4000".into(),
                epoch: 7,
                pool: "gpu0".into(),
                storage: StorageMedium::Device { device: 0 },
            },
        };
        let cases = [
            (mk_replica("node-a:4000", 7, "gpu1", StorageMedium::Device { device: 1 }, 1 << 20), SourceTier::LocalDevice),
            (mk_replica("node-a:4000", 7, "host0", StorageMedium::Host { numa: None, pinned: true }, 1 << 20), SourceTier::LocalHost),
            (mk_replica("node-a:4000", 7, "ssd0", StorageMedium::File { volume: "nvme".into() }, 1 << 20), SourceTier::LocalFile),
            (mk_replica("node-b:4000", 9, "gpu0", StorageMedium::Device { device: 0 }, 1 << 20), SourceTier::RemoteDevice),
            (mk_replica("node-b:4000", 9, "host0", StorageMedium::Host { numa: None, pinned: true }, 1 << 20), SourceTier::RemoteHost),
            (mk_replica("node-b:4000", 9, "ssd0", StorageMedium::File { volume: "nvme".into() }, 1 << 20), SourceTier::RemoteFile),
        ];
        let cfg = PrefixCostConfig::default();
        for (rep, expected) in &cases {
            assert_eq!(cache.classify(rep, &target), *expected);
        }
        let remote_dev_key = cache.rank_key(&cases[3].0, &target, &cfg);
        let local_file_key = cache.rank_key(&cases[2].0, &target, &cfg);
        assert!(remote_dev_key < local_file_key);
    }

    #[test]
    fn profitable_prefix_cutoff_trims_expensive_slow_tail_and_respects_require_complete() {
        let mut cfg = PrefixCostConfig::default();
        cfg.enabled = true;
        cfg.recompute = RecomputeCostModel {
            fixed_overhead_us: 0.0,
            us_per_token: 4.0,
            us_per_ktoken_sq: 0.0,
        };
        let transfers = vec![
            vec![],
            vec![],
            vec![(SourceTier::RemoteFile, 2 * 1024 * 1024)],
            vec![(SourceTier::RemoteFile, 2 * 1024 * 1024)],
        ];
        let cut = compute_profitable_prefix_cutoff(&cfg, &transfers, 4, 64, None, false, |_| true);
        assert_eq!(cut, 2);
        let required = compute_profitable_prefix_cutoff(&cfg, &transfers, 4, 64, None, true, |_| true);
        assert_eq!(required, 4);
        // 1 page of 64 tokens @ 4 us/tok = 256 us > RemoteDevice fixed (120 us), so RemoteDevice probe is worth trying.
        assert!(cfg.should_probe_remote_wave(3, 4, 64, None, false));
        // When RemoteDevice & RemoteHost are disabled (only RemoteFile @ 800 us remains), 1-page tail (256 us) skips remote probe!
        cfg.remote_device.enabled = false;
        cfg.remote_host.enabled = false;
        assert!(!cfg.should_probe_remote_wave(3, 4, 64, None, false));
        assert!(cfg.should_probe_remote_wave(0, 4, 64, None, false));
    }

    #[test]
    fn prefix_cost_profile_presets_support_concise_config_and_partial_overrides() {
        let auto: PrefixCostConfig = serde_json::from_str(r#"{"profile":"auto"}"#).unwrap();
        assert!(auto.enabled);
        assert!(auto.auto_calibrate);
        assert_eq!(auto.remote_device.fixed_overhead_us, 120.0);
        auto.validate().unwrap();

        let static_rdma: PrefixCostConfig =
            serde_json::from_str(r#"{"profile":"static_rdma","cut_alignment_pages":4,"remote_file":{"enabled":false}}"#)
                .unwrap();
        assert!(static_rdma.enabled);
        assert!(!static_rdma.auto_calibrate);
        assert_eq!(static_rdma.cut_alignment_pages, 4);
        assert!(!static_rdma.remote_file.enabled);
        assert_eq!(static_rdma.remote_file.fixed_overhead_us, 800.0);
        static_rdma.validate().unwrap();

        let conservative: PrefixCostConfig =
            serde_json::from_str(r#"{"profile":"conservative","recompute":{"us_per_token":12.0}}"#).unwrap();
        assert!(conservative.enabled && conservative.auto_calibrate);
        assert_eq!(conservative.local_file.min_gain_pages, 2);
        assert_eq!(conservative.remote_file.min_gain_pages, 8);
        assert_eq!(conservative.recompute.us_per_token, 12.0);
        assert_eq!(conservative.recompute.us_per_ktoken_sq, 120.0);
        conservative.validate().unwrap();

        assert!(serde_json::from_str::<PrefixCostConfig>(r#"{"profile":"unknown"}"#).is_err());
        assert!(serde_json::from_str::<PrefixCostConfig>(r#"{"unknown_field":1}"#).is_err());
    }

    #[test]
    fn dynamic_tracker_balances_congested_local_ssd_vs_idle_remote_and_multiple_peers() {
        let cache = SourceDescriptorCache::default();
        let tracker = Arc::new(RuntimeTierCostTracker::default());
        let target = ReplicaKey {
            layout: "full".into(),
            location: Location {
                endpoint: "node-a:4000".into(),
                epoch: 7,
                pool: "dev0".into(),
                storage: StorageMedium::Device { device: 0 },
            },
        };
        let mut cfg = PrefixCostConfig::default();
        cfg.enabled = true;
        cfg.auto_calibrate = true;
        cfg.congestion_weight = 1.0;

        let bytes = 4 * 1024 * 1024;
        let local_ssd = mk_replica("node-a:4000", 7, "ssd0", StorageMedium::File { volume: "nvme".into() }, bytes);
        let peer_b = mk_replica("node-b:4000", 9, "host0", StorageMedium::Host { numa: None, pinned: true }, bytes);
        let peer_c = mk_replica("node-c:4000", 9, "host0", StorageMedium::Host { numa: None, pinned: true }, bytes);

        // Peer B gets heavily loaded with 256 MiB in flight while Peer C is idle.
        let _busy_b = tracker.begin_transfer(SourceTier::RemoteHost, Some("node-b:4000"), 256 * 1024 * 1024);
        let key_b = cache.rank_key_with_runtime(&peer_b, &target, &cfg, &tracker);
        let key_c = cache.rank_key_with_runtime(&peer_c, &target, &cfg, &tracker);
        assert!(key_c < key_b, "idle remote peer must outrank heavily congested peer");

        // Calibrate LocalFile fast (~5 GiB/s => 200 us/MiB) vs RemoteHost (~10 GiB/s => 100 us/MiB),
        // then congest LocalFile with 128 MiB in flight: idle RemoteHost beats congested LocalFile.
        for _ in 0..3 {
            tracker.record_transfer_sample(SourceTier::LocalFile, None, 16 * 1024 * 1024, 3_200.0);
            tracker.record_transfer_sample(SourceTier::RemoteHost, Some("node-c:4000"), 16 * 1024 * 1024, 1_600.0);
        }
        let _busy_ssd = tracker.begin_transfer(SourceTier::LocalFile, None, 128 * 1024 * 1024);
        let key_ssd = cache.rank_key_with_runtime(&local_ssd, &target, &cfg, &tracker);
        let key_c2 = cache.rank_key_with_runtime(&peer_c, &target, &cfg, &tracker);
        assert!(key_c2 < key_ssd, "idle remote host must outrank congested local SSD");
    }

    #[test]
    fn auto_calibrated_compute_vs_fetch_adapts_cutoff_to_observed_model_speed() {
        let tracker = RuntimeTierCostTracker::default();
        let mut cfg = PrefixCostConfig::default();
        cfg.enabled = true;
        cfg.auto_calibrate = true;

        // Observed local SSD ~2 GiB/s (500 us/MiB)
        for _ in 0..4 {
            tracker.record_transfer_sample(SourceTier::LocalFile, None, 16 * 1024 * 1024, 8_000.0);
        }
        // 4 pages, 64 tokens/page, 4 MiB/page on LocalFile (~2000 us/page to fetch).
        let transfers = vec![
            vec![(SourceTier::LocalFile, 4 * 1024 * 1024)],
            vec![(SourceTier::LocalFile, 4 * 1024 * 1024)],
            vec![(SourceTier::LocalFile, 4 * 1024 * 1024)],
            vec![(SourceTier::LocalFile, 4 * 1024 * 1024)],
        ];

        // Fast small model: 5 us/token => 320 us/page to recompute << 2000 us/page fetch => recompute all!
        for _ in 0..4 {
            tracker.record_compute_observation("fast_model", 0, 256, 1_280.0, 0);
        }
        let cut_fast = compute_profitable_prefix_cutoff_with_runtime(
            &cfg, "fast_model", &tracker, &transfers, 4, 64, None, false, |_| true,
        );
        assert_eq!(cut_fast, 0);

        // Compute-heavy model: 200 us/token => 12800 us/page to recompute >> 2000 us/page fetch => fetch all!
        for _ in 0..4 {
            tracker.record_compute_observation("heavy_model", 0, 256, 51_200.0, 0);
        }
        let cut_heavy = compute_profitable_prefix_cutoff_with_runtime(
            &cfg, "heavy_model", &tracker, &transfers, 4, 64, None, false, |_| true,
        );
        assert_eq!(cut_heavy, 4);
    }

    #[test]
    fn remote_over_local_policy_and_empirical_queue_pressure_and_file_probe() {
        let tracker = Arc::new(RuntimeTierCostTracker::default());
        let mut cfg = PrefixCostConfig::default();
        cfg.enabled = true;
        cfg.auto_calibrate = true;

        // Seed LocalFile = 500 us/MiB (2 GiB/s), LocalHost = 40 us/MiB (25 GiB/s),
        // RemoteDevice = 30 us/MiB (33 GiB/s), metadata RTT = 150 us.
        tracker.record_metadata_query_us(150.0);
        for _ in 0..3 {
            tracker.record_transfer_sample(SourceTier::LocalFile, None, 16 * 1024 * 1024, 8_000.0);
            tracker.record_transfer_sample(SourceTier::LocalHost, None, 16 * 1024 * 1024, 640.0);
            tracker.record_transfer_sample(SourceTier::RemoteDevice, Some("peer-1:4000"), 16 * 1024 * 1024, 480.0);
        }
        let page_bytes = 4 * 1024 * 1024;
        // LocalFile (~2350 us) is much slower than RemoteDevice (~240 us) + 150 us RTT => probe remote!
        assert!(tracker.should_consider_remote_over_local(&cfg, SourceTier::LocalFile, page_bytes));
        // Idle LocalHost (~200 us) is faster than RemoteDevice (~240 us) + 150 us RTT => short-circuit locally!
        assert!(!tracker.should_consider_remote_over_local(&cfg, SourceTier::LocalHost, page_bytes));
        // LocalDevice always short-circuits locally.
        assert!(!tracker.should_consider_remote_over_local(&cfg, SourceTier::LocalDevice, page_bytes));
        // When LocalHost is heavily congested (256 MiB in flight), remote comparison unlocks automatically!
        let _busy_host = tracker.begin_transfer(SourceTier::LocalHost, None, 256 * 1024 * 1024);
        assert!(tracker.should_consider_remote_over_local(&cfg, SourceTier::LocalHost, page_bytes));
        drop(_busy_host);

        // Empirical queue-pressure amplification: unloaded baseline = 10 us/tok,
        // loaded (active_inflight = 4) observed at 3x slower => recompute estimate scales up!
        for _ in 0..3 {
            tracker.record_compute_observation("kv_cache", 0, 256, 2_560.0, 1);
        }
        let unloaded_est = tracker.estimate_recompute_us(&cfg, "kv_cache", 0, 256);
        for _ in 0..5 {
            tracker.record_compute_observation("kv_cache", 0, 256, 7_680.0, 4);
        }
        let loaded_est = tracker.estimate_recompute_us(&cfg, "kv_cache", 0, 256);
        assert!(loaded_est > unloaded_est * 1.8, "loaded_est={loaded_est} unloaded_est={unloaded_est}");

        // Startup 4 MiB local file micro-probe calibrates LocalFile cleanly and unlinks temp file.
        let dir = tempfile::tempdir().unwrap();
        let fresh_tracker = RuntimeTierCostTracker::default();
        assert!(fresh_tracker.calibrate_local_file_probe(dir.path()));
        assert!(!fresh_tracker.calibrate_local_file_probe(dir.path()), "second call is a no-op");
        let snap = fresh_tracker.snapshot(&cfg);
        assert!(snap.tiers["LocalFile"].samples >= 2);
    }

    #[test]
    fn compute_regression_separates_quadratic_slope_regardless_of_arrival_order() {
        let mut cfg = PrefixCostConfig::default();
        cfg.enabled = true;
        cfg.auto_calibrate = true;
        let true_cost = |start: usize, extend: usize| -> f64 {
            let end = start + extend;
            let quad = ((end * end - start * start) as f64) / (1024.0 * 1024.0);
            10.0 * (extend as f64) + 50.0 * quad
        };
        let tracker_long_first = RuntimeTierCostTracker::default();
        tracker_long_first.record_compute_observation("m", 0, 16_384, true_cost(0, 16_384), 1);
        tracker_long_first.record_compute_observation("m", 0, 256, true_cost(0, 256), 1);
        let est_16k = tracker_long_first.estimate_recompute_us(&cfg, "m", 0, 16_384);
        let est_32k = tracker_long_first.estimate_recompute_us(&cfg, "m", 0, 32_768);
        assert!((est_16k - true_cost(0, 16_384)).abs() < 50.0, "est_16k={est_16k}");
        assert!((est_32k - true_cost(0, 32_768)).abs() < 200.0, "est_32k={est_32k}");

        let tracker_explore = RuntimeTierCostTracker::default();
        let t1 = tracker_explore.claim_wave_explore_tier(&cfg);
        assert!(t1.is_some());
        let base_us = tracker_explore.estimate_fetch_for_ranking_us(&cfg, t1.unwrap(), None, 4 << 20, None);
        let disc_a = tracker_explore.estimate_fetch_for_ranking_us(&cfg, t1.unwrap(), None, 4 << 20, t1);
        let disc_b = tracker_explore.estimate_fetch_for_ranking_us(&cfg, t1.unwrap(), None, 4 << 20, t1);
        assert!((disc_a - disc_b).abs() < 1e-6, "pure ranking must be deterministic across calls");
        assert!((disc_a - base_us * 0.85).abs() < 1e-3);
    }

    #[test]
    fn rank_key_uses_full_target_bytes_for_split_remote_shards() {
        let target = ReplicaKey {
            layout: "tp1_full".into(),
            location: Location {
                endpoint: "10.0.0.1:9000".into(),
                epoch: 1,
                pool: "gpu0".into(),
                storage: StorageMedium::Device { device: 0 },
            },
        };
        let local_host_full = mk_replica(
            "10.0.0.1:9000",
            1,
            "cpu0",
            StorageMedium::Host { numa: None, pinned: true },
            8 * 1024 * 1024,
        );
        let remote_device_shard = mk_replica(
            "10.0.0.2:9000",
            1,
            "gpu0",
            StorageMedium::Device { device: 0 },
            1024 * 1024,
        );
        let cfg = PrefixCostConfig::default();
        let tracker = RuntimeTierCostTracker::default();
        let cache = SourceDescriptorCache::default();
        let local_key = cache.rank_key_with_runtime_and_explore_bytes(
            &local_host_full,
            &target,
            &cfg,
            &tracker,
            None,
            Some(8 * 1024 * 1024),
        );
        let remote_key = cache.rank_key_with_runtime_and_explore_bytes(
            &remote_device_shard,
            &target,
            &cfg,
            &tracker,
            None,
            Some(8 * 1024 * 1024),
        );
        assert!(
            local_key < remote_key,
            "full local host page (8MB) must outrank a 1MB remote shard when total target transfer is 8MB: {local_key:?} vs {remote_key:?}"
        );
    }
}
