//! Engine-entrypoint DP-scoped token budget tracker for Data-Flow-disabled mode.
//!
//! When external Data Flow MM KV pool reporting is disabled, the LLM engine
//! entrypoint initializes one total token capacity per DP rank (from the
//! engine's resolved token capacity) and atomically reserves/releases estimated
//! tokens on every request admit/decode/finish. Control Flow's `LoadReport`
//! consumes this snapshot in the exact same `resources.dp[dp].pools` format as
//! MM, so upstream `load_balance.requests_kv.v1` and backpressure work identically
//! for both SGLang and TokenSpeed without a second routing protocol.
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

#[derive(Debug)]
struct DpSlot {
    capacity: u64,
    used: AtomicU64,
    active_requests: AtomicU64,
}

/// Thread-safe, lock-free per-DP token budget estimator shared by the engine
/// entrypoint and the Control Flow load-reporting service.
#[derive(Clone, Debug)]
pub struct DpTokenBudget {
    dps: Arc<Vec<DpSlot>>,
}

/// RAII reservation guard: automatically releases reserved tokens on drop or
/// explicit completion/cancellation, so leaked or cancelled requests never
/// permanently inflate reported load.
pub struct DpTokenLease {
    budget: DpTokenBudget,
    dp_rank: usize,
    reserved: u64,
    active: bool,
}

impl DpTokenBudget {
    /// Create a DP-scoped token budget with identical per-DP capacity.
    pub fn uniform(dp_size: usize, tokens_per_dp: u64) -> Result<Self, String> {
        if dp_size == 0 {
            return Err("dp_size must be at least 1".into());
        }
        if tokens_per_dp == 0 {
            return Err("tokens_per_dp must be positive".into());
        }
        Self::per_dp(vec![tokens_per_dp; dp_size])
    }

    /// Create a DP-scoped token budget with explicit per-DP capacities.
    pub fn per_dp(capacities: Vec<u64>) -> Result<Self, String> {
        if capacities.is_empty() {
            return Err("dp token budget requires at least one DP rank".into());
        }
        if capacities.iter().any(|&c| c == 0) {
            return Err("each DP token capacity must be positive".into());
        }
        let dps = capacities
            .into_iter()
            .map(|capacity| DpSlot {
                capacity,
                used: AtomicU64::new(0),
                active_requests: AtomicU64::new(0),
            })
            .collect();
        Ok(Self { dps: Arc::new(dps) })
    }

    pub fn dp_size(&self) -> usize {
        self.dps.len()
    }

    /// Reserve `tokens` on `dp_rank` at request admission.
    pub fn reserve(&self, dp_rank: usize, tokens: u64) -> Result<DpTokenLease, String> {
        let slot = self
            .dps
            .get(dp_rank)
            .ok_or_else(|| format!("dp_rank {dp_rank} out of bounds for dp_size={}", self.dps.len()))?;
        slot.used.fetch_add(tokens, Ordering::AcqRel);
        slot.active_requests.fetch_add(1, Ordering::AcqRel);
        Ok(DpTokenLease {
            budget: self.clone(),
            dp_rank,
            reserved: tokens,
            active: true,
        })
    }

    /// Increment reserved tokens for an active lease (e.g., as decode progresses).
    pub fn add_tokens(&self, dp_rank: usize, delta: u64) {
        if let Some(slot) = self.dps.get(dp_rank) {
            slot.used.fetch_add(delta, Ordering::AcqRel);
        }
    }

    fn release_raw(&self, dp_rank: usize, tokens: u64, decrement_req: bool) {
        if let Some(slot) = self.dps.get(dp_rank) {
            let _ = slot
                .used
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    Some(cur.saturating_sub(tokens))
                });
            if decrement_req {
                let _ = slot.active_requests.fetch_update(
                    Ordering::AcqRel,
                    Ordering::Acquire,
                    |cur| Some(cur.saturating_sub(1)),
                );
            }
        }
    }

    /// Snapshot `(capacity, used, available)` for one DP rank.
    pub fn snapshot_dp(&self, dp_rank: usize) -> Option<(u64, u64, u64)> {
        let slot = self.dps.get(dp_rank)?;
        let used = slot.used.load(Ordering::Acquire);
        let available = slot.capacity.saturating_sub(used);
        Some((slot.capacity, used, available))
    }

    /// Emit a Control-Flow-compatible `LoadReport` resources JSON payload:
    /// `{"dp": {"0": {"pools": {"engine_tokens_dp0": {"kinds": ["kv"], "load": {"capacity": C, "available": A}}}}}}`
    /// consumed directly by `ReportingConfig::report` and `load_balance.requests_kv.v1`.
    pub fn load_report_resources_json(&self) -> Value {
        let mut dp_map = serde_json::Map::with_capacity(self.dps.len());
        for (idx, slot) in self.dps.iter().enumerate() {
            let used = slot.used.load(Ordering::Acquire);
            let available = slot.capacity.saturating_sub(used);
            let pool_name = format!("engine_tokens_dp{idx}");
            dp_map.insert(
                idx.to_string(),
                json!({
                    "pools": {
                        pool_name: {
                            "kinds": ["kv"],
                            "load": {
                                "capacity": slot.capacity,
                                "available": available,
                                "used": used,
                                "active_requests": slot.active_requests.load(Ordering::Acquire),
                            }
                        }
                    }
                }),
            );
        }
        json!({ "dp": dp_map })
    }
}

impl DpTokenLease {
    pub fn dp_rank(&self) -> usize {
        self.dp_rank
    }

    pub fn reserved_tokens(&self) -> u64 {
        self.reserved
    }

    pub fn grow(&mut self, delta: u64) {
        if self.active && delta > 0 {
            self.budget.add_tokens(self.dp_rank, delta);
            self.reserved = self.reserved.saturating_add(delta);
        }
    }

    pub fn release(mut self) {
        if self.active {
            self.active = false;
            self.budget.release_raw(self.dp_rank, self.reserved, true);
        }
    }
}

impl Drop for DpTokenLease {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            self.budget.release_raw(self.dp_rank, self.reserved, true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dp_token_budget_tracks_reserve_grow_release_and_emits_kv_load_shape() {
        let budget = DpTokenBudget::uniform(2, 1000).unwrap();
        let mut l0 = budget.reserve(0, 300).unwrap();
        let l1 = budget.reserve(1, 1200).unwrap();

        assert_eq!(budget.snapshot_dp(0), Some((1000, 300, 700)));
        assert_eq!(budget.snapshot_dp(1), Some((1000, 1200, 0)));

        l0.grow(50);
        assert_eq!(budget.snapshot_dp(0), Some((1000, 350, 650)));

        let payload = budget.load_report_resources_json();
        assert_eq!(payload["dp"]["0"]["pools"]["engine_tokens_dp0"]["kinds"], json!(["kv"]));
        assert_eq!(payload["dp"]["0"]["pools"]["engine_tokens_dp0"]["load"]["capacity"], 1000);
        assert_eq!(payload["dp"]["0"]["pools"]["engine_tokens_dp0"]["load"]["available"], 650);
        assert_eq!(payload["dp"]["1"]["pools"]["engine_tokens_dp1"]["load"]["available"], 0);

        drop(l1);
        l0.release();
        assert_eq!(budget.snapshot_dp(0), Some((1000, 0, 1000)));
        assert_eq!(budget.snapshot_dp(1), Some((1000, 0, 1000)));
    }
}
