//! Shared sliding-window metric tracker (default 5 minutes = 10 × 30s slices)
//! and compact mergeable log-linear histogram digest for true multi-node
//! P50/P90/P95/P99/mean/variance across any role or interface.
//!
//! Wire payload stays O(non-empty bins) (~5-25 `(bin, count)` pairs = ~200B per
//! metric regardless of request count) while preserving <= 2.5% relative quantile
//! error across `[0.01, 1e12]`.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

pub const DEFAULT_WINDOW_SECONDS: u64 = 300;
pub const DEFAULT_SLICE_SECONDS: u64 = 30;
pub const WINDOW_SECONDS: u64 = DEFAULT_WINDOW_SECONDS;
pub const SLICE_SECONDS: u64 = DEFAULT_SLICE_SECONDS;
const BIN_BASE: f64 = 0.01;
const BIN_LOG_FACTOR: f64 = 0.04879016416943205; // ln(1.05)
const BIN_STEP_RATIO: f64 = 1.05;

#[inline]
pub fn current_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[inline]
pub fn value_to_bin(value: f64) -> u16 {
    if !value.is_finite() || value <= 0.0 {
        return 0;
    }
    if value < BIN_BASE {
        return 1;
    }
    let idx = ((value / BIN_BASE).ln() / BIN_LOG_FACTOR).floor();
    let clamped = idx.clamp(0.0, (u16::MAX - 2) as f64) as u16;
    clamped.saturating_add(1)
}

#[inline]
pub fn bin_midpoint(bin: u16) -> f64 {
    if bin == 0 {
        return 0.0;
    }
    let low = BIN_BASE * BIN_STEP_RATIO.powi((bin - 1) as i32);
    low * (1.0 + 0.5 * (BIN_STEP_RATIO - 1.0))
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricDigest {
    pub n: u64,
    pub sum: f64,
    pub sum_sq: f64,
    pub min: f64,
    pub max: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bins: Vec<(u16, u64)>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MetricSummary {
    pub count: u64,
    pub mean: f64,
    pub variance: f64,
    pub p50: f64,
    pub p90: f64,
    pub p95: f64,
    pub p99: f64,
    pub min: f64,
    pub max: f64,
    pub window_seconds: u64,
}

#[derive(Clone, Debug, Default)]
struct SliceBucket {
    slice_id: u64,
    n: u64,
    sum: f64,
    sum_sq: f64,
    min: f64,
    max: f64,
    bins: BTreeMap<u16, u64>,
}

impl SliceBucket {
    fn reset(&mut self, slice_id: u64) {
        self.slice_id = slice_id;
        self.n = 0;
        self.sum = 0.0;
        self.sum_sq = 0.0;
        self.min = f64::INFINITY;
        self.max = f64::NEG_INFINITY;
        self.bins.clear();
    }

    fn record(&mut self, value: f64) {
        if self.n == 0 {
            self.min = value;
            self.max = value;
        } else {
            self.min = self.min.min(value);
            self.max = self.max.max(value);
        }
        self.n = self.n.saturating_add(1);
        self.sum += value;
        self.sum_sq += value * value;
        *self.bins.entry(value_to_bin(value)).or_insert(0) += 1;
    }
}

#[derive(Clone, Debug)]
pub struct WindowedMetricSeries {
    slice_seconds: u64,
    slices: Vec<SliceBucket>,
}

impl Default for WindowedMetricSeries {
    fn default() -> Self {
        Self::with_window(DEFAULT_WINDOW_SECONDS, DEFAULT_SLICE_SECONDS)
    }
}

impl WindowedMetricSeries {
    pub fn with_window(window_seconds: u64, slice_seconds: u64) -> Self {
        let slice_s = slice_seconds.max(1);
        let num_slices = ((window_seconds.max(slice_s) + slice_s - 1) / slice_s).clamp(1, 120) as usize;
        Self {
            slice_seconds: slice_s,
            slices: (0..num_slices).map(|_| SliceBucket::default()).collect(),
        }
    }

    pub fn record(&mut self, value: f64, now_secs: u64) {
        if !value.is_finite() {
            return;
        }
        let num_slices = self.slices.len();
        let slice_id = now_secs / self.slice_seconds;
        let slot = (slice_id as usize) % num_slices;
        let bucket = &mut self.slices[slot];
        if bucket.slice_id != slice_id {
            bucket.reset(slice_id);
        }
        bucket.record(value);
    }

    pub fn snapshot(&self, now_secs: u64) -> Option<MetricDigest> {
        let num_slices = self.slices.len() as u64;
        let cur_slice = now_secs / self.slice_seconds;
        let oldest_slice = cur_slice.saturating_sub(num_slices.saturating_sub(1));
        let mut total_n = 0u64;
        let mut total_sum = 0.0f64;
        let mut total_sum_sq = 0.0f64;
        let mut global_min = f64::INFINITY;
        let mut global_max = f64::NEG_INFINITY;
        let mut merged_bins: BTreeMap<u16, u64> = BTreeMap::new();
        for bucket in &self.slices {
            if bucket.n == 0 || bucket.slice_id < oldest_slice || bucket.slice_id > cur_slice {
                continue;
            }
            total_n = total_n.saturating_add(bucket.n);
            total_sum += bucket.sum;
            total_sum_sq += bucket.sum_sq;
            global_min = global_min.min(bucket.min);
            global_max = global_max.max(bucket.max);
            for (&bin, &cnt) in &bucket.bins {
                *merged_bins.entry(bin).or_insert(0) += cnt;
            }
        }
        if total_n == 0 {
            return None;
        }
        Some(MetricDigest {
            n: total_n,
            sum: total_sum,
            sum_sq: total_sum_sq,
            min: global_min,
            max: global_max,
            bins: merged_bins.into_iter().collect(),
        })
    }
}

/// Thread-safe generic sliding-window store usable by any native role or interface.
#[derive(Default)]
pub struct WindowedMetricStore {
    series: Mutex<BTreeMap<String, WindowedMetricSeries>>,
}

impl WindowedMetricStore {
    pub fn record(&self, metric: &str, value: f64) {
        self.record_at(metric, value, current_unix_secs());
    }

    pub fn record_at(&self, metric: &str, value: f64, now_secs: u64) {
        if metric.is_empty() || !value.is_finite() {
            return;
        }
        let mut guard = self.series.lock().unwrap();
        if let Some(series) = guard.get_mut(metric) {
            series.record(value, now_secs);
        } else {
            let mut series = WindowedMetricSeries::default();
            series.record(value, now_secs);
            guard.insert(metric.to_owned(), series);
        }
    }

    pub fn record_batch(&self, samples: &[(&str, f64)]) {
        if samples.is_empty() {
            return;
        }
        let now_secs = current_unix_secs();
        let mut guard = self.series.lock().unwrap();
        for &(metric, value) in samples {
            if metric.is_empty() || !value.is_finite() {
                continue;
            }
            if let Some(series) = guard.get_mut(metric) {
                series.record(value, now_secs);
            } else {
                let mut series = WindowedMetricSeries::default();
                series.record(value, now_secs);
                guard.insert(metric.to_owned(), series);
            }
        }
    }

    pub fn snapshot_digests(&self) -> BTreeMap<String, MetricDigest> {
        let now_secs = current_unix_secs();
        let guard = self.series.lock().unwrap();
        let mut out = BTreeMap::new();
        for (key, series) in guard.iter() {
            if let Some(digest) = series.snapshot(now_secs) {
                out.insert(key.clone(), digest);
            }
        }
        out
    }

    pub fn snapshot_means(&self) -> BTreeMap<String, f64> {
        let digests = self.snapshot_digests();
        let mut out = BTreeMap::new();
        let round2 = |val: f64| (val * 100.0).round() / 100.0;
        for (key, digest) in digests {
            if digest.n > 0 {
                out.insert(key, round2(digest.sum / (digest.n as f64)));
            }
        }
        out
    }
}

fn quantile_from_bins(
    bins: &BTreeMap<u16, u64>,
    total_n: u64,
    quantile: f64,
    min_val: f64,
    max_val: f64,
) -> f64 {
    if total_n == 0 || bins.is_empty() {
        return min_val;
    }
    let rank = ((quantile.clamp(0.0, 1.0) * (total_n as f64)).ceil() as u64).max(1);
    let mut running = 0u64;
    for (&bin, &cnt) in bins {
        running = running.saturating_add(cnt);
        if running >= rank {
            return bin_midpoint(bin).clamp(min_val, max_val);
        }
    }
    max_val
}

impl MetricDigest {
    pub fn merge_all<'a>(digests: impl IntoIterator<Item = &'a MetricDigest>) -> Option<MetricSummary> {
        let mut total_n = 0u64;
        let mut total_sum = 0.0f64;
        let mut total_sum_sq = 0.0f64;
        let mut global_min = f64::INFINITY;
        let mut global_max = f64::NEG_INFINITY;
        let mut merged_bins: BTreeMap<u16, u64> = BTreeMap::new();
        for digest in digests {
            if digest.n == 0
                || !digest.sum.is_finite()
                || !digest.sum_sq.is_finite()
                || !digest.min.is_finite()
                || !digest.max.is_finite()
            {
                continue;
            }
            total_n = total_n.saturating_add(digest.n);
            total_sum += digest.sum;
            total_sum_sq += digest.sum_sq;
            global_min = global_min.min(digest.min);
            global_max = global_max.max(digest.max);
            for &(bin, cnt) in &digest.bins {
                if cnt > 0 {
                    *merged_bins.entry(bin).or_insert(0) += cnt;
                }
            }
        }
        if total_n == 0 {
            return None;
        }
        let mean = total_sum / (total_n as f64);
        let variance = ((total_sum_sq / (total_n as f64)) - mean * mean).max(0.0);
        let round2 = |val: f64| (val * 100.0).round() / 100.0;
        Some(MetricSummary {
            count: total_n,
            mean: round2(mean),
            variance: round2(variance),
            p50: round2(quantile_from_bins(&merged_bins, total_n, 0.50, global_min, global_max)),
            p90: round2(quantile_from_bins(&merged_bins, total_n, 0.90, global_min, global_max)),
            p95: round2(quantile_from_bins(&merged_bins, total_n, 0.95, global_min, global_max)),
            p99: round2(quantile_from_bins(&merged_bins, total_n, 0.99, global_min, global_max)),
            min: round2(global_min),
            max: round2(global_max),
            window_seconds: DEFAULT_WINDOW_SECONDS,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windowed_series_expires_after_5min_and_merges_true_multi_node_p99() {
        let mut node_a = WindowedMetricSeries::default();
        let mut node_b = WindowedMetricSeries::default();

        node_a.record(9999.0, 100);
        for idx in 0..495 {
            node_a.record(10.0 + (idx % 3) as f64, 480);
            node_b.record(10.0 + (idx % 3) as f64, 490);
        }
        for _ in 0..5 {
            node_a.record(500.0, 495);
            node_b.record(500.0, 495);
        }
        let digest_a = node_a.snapshot(500).expect("digest a");
        let digest_b = node_b.snapshot(500).expect("digest b");
        assert_eq!(digest_a.n, 500);
        assert_eq!(digest_b.n, 500);
        assert!(digest_a.bins.len() <= 10);

        for _ in 0..5 {
            node_b.record(500.0, 499);
        }
        let digest_b2 = node_b.snapshot(500).expect("digest b2");
        let merged = MetricDigest::merge_all([&digest_a, &digest_b2]).expect("merged");
        assert_eq!(merged.count, 1005);
        assert!(merged.p50 >= 9.5 && merged.p50 <= 13.0);
        assert!(merged.p99 >= 475.0 && merged.p99 <= 500.0);
    }
}
