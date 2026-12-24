//! Native cancellation hook single-flight, bounded receipts and tombstone cache.
use super::ordered_cache::OrderedCache;
use crate::protocol::ids::RequestKey;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::time::Instant;

/// Correlation for one original endpoint drain, never resource authority.
/// The endpoint must match it against its live owned drain ledger.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EndpointDrainTicket {
    pub version: u8,
    pub owner: String,
    pub sequence: u64,
    pub generations: Vec<String>,
}
impl EndpointDrainTicket {
    pub(crate) fn valid(&self) -> bool {
        self.version == 1 && !self.owner.is_empty() && self.sequence != 0
            && self.generations.iter().all(|generation|!generation.is_empty())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CancelReceiptState {
    /// Cancellation was accepted; physical work may still be draining.
    Accepted,
    Drained,
    Partial,
    NotFound,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CancelReceipt {
    pub cancel_id: String,
    pub state: CancelReceiptState,
    #[serde(default)]
    pub target_gc_ids: Vec<String>,
    #[serde(default)]
    pub expected_instances: Vec<String>,
    #[serde(default)]
    pub acked_instances: Vec<String>,
    #[serde(default)]
    pub failures: IndexMap<String, String>,
}
impl CancelReceipt {
    pub fn checked_targets(self)->crate::Result<Vec<String>> {
        if !self.failures.is_empty() || self.state==CancelReceiptState::Partial {
            return Err(crate::Error::Runtime(format!("cancel graph call was accepted but backend cancellation failed: {:?}",self.failures)));
        }
        Ok(self.target_gc_ids)
    }
    /// Callers reopening admission or releasing resources need physical proof,
    /// not merely a successfully accepted cancellation request.
    pub fn checked_drained_targets(self)->crate::Result<Vec<String>> {
        if self.state==CancelReceiptState::Accepted {
            return Err(crate::Error::Runtime("cancel graph call was accepted but physical drain is pending".into()));
        }
        self.checked_targets()
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InterfaceCancelContext {
    #[serde(default)]
    pub release_session: bool,
    pub request: RequestKey,
    pub cancel_id: String,
    pub reason: String,
    pub role: String,
    pub interface_name: String,
    #[serde(default)]
    pub node_keys: Vec<String>,
    #[serde(default)]
    pub activation_ids: Vec<String>,
    #[serde(default)]
    pub dp_indices: Vec<i64>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookStyle {
    Typed,
    Legacy,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookOutcome {
    NotConfigured,
    Succeeded,
    Failed,
    TimedOut,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HookResult {
    pub outcome: HookOutcome,
    #[serde(default)]
    pub detail: String,
}
impl HookResult {
    pub fn ok(&self) -> bool {
        matches!(
            self.outcome,
            HookOutcome::NotConfigured | HookOutcome::Succeeded
        )
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HookKey {
    pub cancel_id: String,
    pub request: RequestKey,
    pub interface_name: String,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "state", content = "result", rename_all = "snake_case")]
pub enum HookAdmission {
    Owner,
    Waiting,
    Completed(HookResult),
}

pub struct CancelHookLedger {
    completed: OrderedCache<HookKey, (f64, HookResult)>,
    running: HashSet<HookKey>,
    ttl_s: f64,
    limit: usize,
    epoch: Instant,
}
impl Default for CancelHookLedger {
    fn default() -> Self {
        Self::new(300.0, 4096)
    }
}
impl CancelHookLedger {
    pub fn new(ttl_s: f64, limit: usize) -> Self {
        Self {
            completed: OrderedCache::new(),
            running: HashSet::new(),
            ttl_s,
            limit: limit.max(1),
            epoch: Instant::now(),
        }
    }
    pub fn begin(&mut self, key: HookKey) -> HookAdmission {
        self.begin_at(key, self.epoch.elapsed().as_secs_f64())
    }
    pub fn begin_at(&mut self, key: HookKey, now: f64) -> HookAdmission {
        while self
            .completed
            .first()
            .is_some_and(|(_, (created, _))| now - created >= self.ttl_s)
        {
            self.completed.pop_first();
        }
        if let Some(entry) = self.completed.remove(&key) {
            let result = entry.1.clone();
            self.completed.insert(key, entry);
            return HookAdmission::Completed(result);
        }
        if self.running.insert(key) {
            HookAdmission::Owner
        } else {
            HookAdmission::Waiting
        }
    }
    pub fn finish(&mut self, key: &HookKey, result: HookResult) -> bool {
        self.finish_at(key, result, self.epoch.elapsed().as_secs_f64())
    }
    pub fn finish_at(&mut self, key: &HookKey, result: HookResult, now: f64) -> bool {
        if !self.running.remove(key) {
            return false;
        }
        self.completed.remove(key);
        self.completed.insert(key.clone(), (now, result));
        while self.completed.len() > self.limit {
            self.completed.pop_first();
        }
        true
    }
    /// Caller cancellation wakes waiting Python futures but does not cache the
    /// receipt: a later explicit invocation may take ownership again.
    pub fn abandon(&mut self, key: &HookKey) -> bool {
        self.running.remove(key)
    }
    pub fn running_len(&self) -> usize {
        self.running.len()
    }
    pub fn completed_len(&self) -> usize {
        self.completed.len()
    }
}

pub struct ActivationCancelCache {
    cache: OrderedCache<RequestKey, (bool, f64)>,
    active_ttl_s: f64,
    cancelled_ttl_s: f64,
    limit: usize,
    epoch: Instant,
}
impl ActivationCancelCache {
    pub fn new(active_cache_ms: f64, cancelled_ttl_s: f64, limit: usize) -> Self {
        Self {
            cache: OrderedCache::new(),
            active_ttl_s: active_cache_ms.max(0.0) / 1000.0,
            cancelled_ttl_s: cancelled_ttl_s.max(1.0),
            limit: limit.max(1),
            epoch: Instant::now(),
        }
    }
    pub fn now(&self) -> f64 {
        self.epoch.elapsed().as_secs_f64()
    }
    pub fn is_marked_cancelled(&self, request: &RequestKey) -> bool {
        let now = self.epoch.elapsed().as_secs_f64();
        self.cache
            .get(request)
            .is_some_and(|(cancelled, expires)| *cancelled && *expires > now)
    }
    pub fn lookup(&mut self, request: &RequestKey) -> Option<bool> {
        self.lookup_at(request, self.epoch.elapsed().as_secs_f64())
    }
    pub fn probe(&mut self, request: &RequestKey) -> (Option<bool>, f64) {
        let now = self.epoch.elapsed().as_secs_f64();
        (self.lookup_at(request, now), now)
    }
    pub fn lookup_at(&mut self, request: &RequestKey, now: f64) -> Option<bool> {
        let (cancelled, expires) = *self.cache.get(request)?;
        if expires > now {
            self.cache.touch(request);
            Some(cancelled)
        } else {
            self.cache.remove(request);
            None
        }
    }
    pub fn observe(&mut self, request: RequestKey, cancelled: bool) -> bool {
        let now = self.epoch.elapsed().as_secs_f64();
        self.observe_at(request, cancelled, now, now)
    }
    pub fn observe_started(&mut self, request: RequestKey, cancelled: bool, started: f64) -> bool {
        self.observe_at(
            request,
            cancelled,
            started,
            self.epoch.elapsed().as_secs_f64(),
        )
    }
    pub fn observe_at(
        &mut self,
        request: RequestKey,
        cancelled: bool,
        started: f64,
        now: f64,
    ) -> bool {
        if self
            .cache
            .get(&request)
            .is_some_and(|(cached, expires)| *cached && *expires > now)
        {
            return true;
        }
        let ttl = if cancelled {
            self.cancelled_ttl_s
        } else {
            self.active_ttl_s
        };
        if ttl > 0.0 {
            self.cache.remove(&request);
            self.cache.insert(request, (cancelled, started + ttl));
            self.trim();
        }
        cancelled
    }
    pub fn mark_cancelled(&mut self, request: RequestKey) {
        let now = self.epoch.elapsed().as_secs_f64();
        self.mark_cancelled_at(request, now);
    }
    pub fn mark_cancelled_at(&mut self, request: RequestKey, now: f64) {
        self.cache.remove(&request);
        self.cache
            .insert(request, (true, now + self.cancelled_ttl_s));
        self.trim();
    }
    fn trim(&mut self) {
        while self.cache.len() > self.limit {
            self.cache.pop_first();
        }
    }
    pub fn len(&self) -> usize {
        self.cache.len()
    }
    pub fn entry(&self, request: &RequestKey) -> Option<(bool, f64)> {
        self.cache.get(request).copied()
    }
    pub fn keys(&self) -> HashSet<RequestKey> {
        self.cache.keys().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn key(index: usize) -> HookKey {
        HookKey {
            cancel_id: format!("c{index}"),
            request: RequestKey::new("s", "g").unwrap(),
            interface_name: "run".into(),
        }
    }
    fn success() -> HookResult {
        HookResult {
            outcome: HookOutcome::Succeeded,
            detail: String::new(),
        }
    }
    #[test]
    fn hook_singleflight_and_bounded_receipts() {
        let mut ledger = CancelHookLedger::new(5.0, 2);
        assert_eq!(ledger.begin_at(key(1), 0.0), HookAdmission::Owner);
        assert_eq!(ledger.begin_at(key(1), 1.0), HookAdmission::Waiting);
        assert!(ledger.finish_at(&key(1), success(), 2.0));
        assert_eq!(
            ledger.begin_at(key(1), 3.0),
            HookAdmission::Completed(success())
        );
        for index in 2..4 {
            ledger.begin_at(key(index), 3.0);
            ledger.finish_at(&key(index), success(), 3.0);
        }
        assert_eq!(ledger.completed_len(), 2);
        assert_eq!(ledger.begin_at(key(1), 3.0), HookAdmission::Owner);
        assert!(ledger.abandon(&key(1)));
        assert_eq!(ledger.begin_at(key(2), 9.0), HookAdmission::Owner);
    }
    #[test]
    fn cancellation_mark_wins_lookup_race_and_active_cache_expires() {
        let request = RequestKey::new("s", "g").unwrap();
        let mut cache = ActivationCancelCache::new(20.0, 2.0, 2);
        assert_eq!(cache.lookup_at(&request, 0.0), None);
        assert!(!cache.observe_at(request.clone(), false, 0.0, 0.0));
        assert_eq!(cache.lookup_at(&request, 0.01), Some(false));
        assert_eq!(cache.lookup_at(&request, 0.03), None);
        cache.mark_cancelled_at(request.clone(), 1.0);
        assert!(cache.observe_at(request.clone(), false, 0.99, 1.01));
        assert_eq!(cache.lookup_at(&request, 1.5), Some(true));
        assert_eq!(cache.lookup_at(&request, 3.1), None);
    }
    #[test]
    fn hook_lru_keeps_original_created_time_and_front_only_expiry() {
        let mut ledger = CancelHookLedger::new(5.0, 3);
        for index in 0..3 {
            assert_eq!(
                ledger.begin_at(key(index), index as f64),
                HookAdmission::Owner
            );
            assert!(ledger.finish_at(&key(index), success(), index as f64));
        }
        assert_eq!(
            ledger.begin_at(key(0), 3.0),
            HookAdmission::Completed(success())
        );
        // The original OrderedDict only expires its oldest LRU prefix; a
        // live first entry prevents expiring the older-created MRU entry.
        assert_eq!(
            ledger.begin_at(key(0), 5.0),
            HookAdmission::Completed(success())
        );
        assert_eq!(ledger.begin_at(key(0), 7.0), HookAdmission::Owner);
        assert_eq!(ledger.completed_len(), 0);
    }
    #[test]
    fn active_probe_cache_eviction_and_expiration_keep_exact_boundaries() {
        let request = |index| RequestKey::new("s", format!("g{index}")).unwrap();
        let mut cache = ActivationCancelCache::new(20.0, 2.0, 3);
        for index in 0..3 {
            assert!(!cache.observe_at(request(index), false, 0.0, 0.0));
        }
        assert_eq!(cache.lookup_at(&request(0), 0.01), Some(false));
        assert!(!cache.observe_at(request(3), false, 0.01, 0.01));
        assert_eq!(cache.lookup_at(&request(1), 0.01), None);
        assert_eq!(cache.lookup_at(&request(0), 0.02), None);
        cache.mark_cancelled_at(request(4), 1.0);
        assert!(cache.observe_at(request(4), false, 1.01, 1.01));
        assert_eq!(cache.lookup_at(&request(4), 3.0), None);
        assert_eq!(cache.len(), 2);
    }
}

#[cfg(test)]
mod receipt_tests {
    use super::*;
    #[test]
    fn accepted_receipt_is_not_a_physical_completion_proof() {
        let receipt=CancelReceipt {cancel_id:"c".into(),state:CancelReceiptState::Accepted,
            target_gc_ids:vec!["g".into()],expected_instances:vec![],acked_instances:vec![],failures:IndexMap::new()};
        assert_eq!(serde_json::to_value(&receipt).unwrap()["state"],"accepted");
        assert_eq!(receipt.clone().checked_targets().unwrap(),["g"]);
        assert!(receipt.clone().checked_drained_targets().unwrap_err().to_string().contains("physical drain is pending"));
        let mut drained=receipt;drained.state=CancelReceiptState::Drained;
        assert_eq!(drained.checked_drained_targets().unwrap(),["g"]);
    }
}
