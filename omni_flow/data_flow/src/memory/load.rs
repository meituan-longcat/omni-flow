//! Advisory load only. Physical allocation and completion remain owned by the
//! pool arena. Each filter dies with its pool, including on re-registration.
use super::PoolUsage;
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PoolLoad {
    pub capacity: usize,
    pub available: usize,
    /// Allocatable headroom including immediately reclaimable idle cached
    /// slots (excluding actively leased, writing, removing, or protected
    /// slots). Optional for backwards-compatible wire consumers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_available: Option<usize>,
    pub page_bytes: usize,
    pub remaining_pct: f64,
    pub load_pct: f64,
    pub smoothed_load_pct: f64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag="kind",rename_all="snake_case",deny_unknown_fields)]
pub enum PoolLoadScope { Shared, DataParallel { index:u32 } }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PoolLoadRow {
    #[serde(default)] pub load_scope:Option<PoolLoadScope>,
    pub location: super::Location,
    pub load: PoolLoad,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PoolLoadSnapshot {
    pub endpoint: String,
    pub epoch: u64,
    pub pools: std::collections::BTreeMap<String, PoolLoadRow>,
}

#[derive(Default)]
pub(super) struct LoadFilter {
    last: Option<(Instant, f64)>,
}
impl LoadFilter {
    pub fn sample(&mut self, usage: PoolUsage, window: Duration, now: Instant) -> PoolLoad {
        // Zero capacity is unavailable, not an infinitely empty resource.
        let remaining = if usage.capacity == 0 { 0.0 } else {
            100.0 * usage.available.min(usage.capacity) as f64 / usage.capacity as f64
        };
        let raw = 100.0 - remaining;
        let smooth = match self.last {
            Some((previous, old)) if raw < old && !window.is_zero() => {
                let elapsed = now.saturating_duration_since(previous).as_secs_f64();
                raw + (old - raw) * (-elapsed / window.as_secs_f64()).exp()
            }
            _ => raw,
        };
        self.last = Some((now, smooth));
        PoolLoad {capacity: usage.capacity, available: usage.available,
            effective_available: None,
            page_bytes: usage.page_bytes, remaining_pct: remaining,
            load_pct: raw, smoothed_load_pct: smooth}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn usage(free: usize) -> PoolUsage { PoolUsage {capacity:100, available:free, page_bytes:64} }
    #[test]
    fn pressure_rises_immediately_and_recovery_is_time_smoothed() {
        let mut filter = LoadFilter::default();
        let now = Instant::now();
        let window = Duration::from_millis(300);
        assert_eq!(filter.sample(usage(100),window,now).smoothed_load_pct,0.0);
        assert_eq!(filter.sample(usage(0),window,now).smoothed_load_pct,100.0);
        let recovered = filter.sample(usage(100),window,now+window);
        assert_eq!(recovered.remaining_pct,100.0);
        assert_eq!(recovered.load_pct,0.0);
        assert!((recovered.smoothed_load_pct - 100.0 / std::f64::consts::E).abs()<1e-10);
        // More calls without elapsed time must not accelerate recovery.
        assert_eq!(filter.sample(usage(100),window,now+window).smoothed_load_pct,recovered.smoothed_load_pct);
        assert_eq!(filter.sample(usage(0),window,now+window).smoothed_load_pct,100.0);
    }
    #[test]
    fn zero_capacity_and_disabled_smoothing_are_explicit() {
        let mut filter = LoadFilter::default();
        let now = Instant::now();
        assert_eq!(filter.sample(PoolUsage {capacity:0,available:0,page_bytes:64},Duration::ZERO,now).load_pct,100.0);
        assert_eq!(filter.sample(usage(100),Duration::ZERO,now).smoothed_load_pct,0.0);
    }
}
