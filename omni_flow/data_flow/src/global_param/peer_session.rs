use crate::core::layout::LayoutSpec;
use crate::global_param::replicas::ReplicaKey;
use crate::global_param::request_refs::RankComponent;
use crate::lifecycle::OwnerToken;
use crate::memory::{Allocation, Location};
use crate::types::{DataFlowError, Result};
use omni_native_runtime::io::{AsyncMutex, Notify};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub use crate::global_param::limits::{
    DEFAULT_TABLE_LIMIT as PEER_SESSION_MAX_PAGES,
    PEER_SESSION_DEFAULT_TTL_MS,
    PEER_SESSION_MAX_PEERS,
    PEER_SESSION_MAX_TTL_MS,
    PEER_SESSION_MIN_TTL_MS,
};

pub const PEER_SESSION_MAX_TAIL_HISTORY: usize = 4;

pub fn bound_tail_history(
    history: &mut BTreeMap<String, serde_json::Map<String, Value>>,
    max_kv_len: usize,
) {
    history.retain(|position, _| position.parse::<usize>().is_ok_and(|pos| pos <= max_kv_len));
    if history.len() <= PEER_SESSION_MAX_TAIL_HISTORY {
        return;
    }
    let mut parsed: Vec<(usize, String)> = history
        .keys()
        .filter_map(|key| key.parse::<usize>().ok().map(|pos| (pos, key.clone())))
        .collect();
    parsed.sort_unstable_by_key(|(pos, _)| *pos);
    let remove_count = parsed.len().saturating_sub(PEER_SESSION_MAX_TAIL_HISTORY);
    for (_, key) in parsed.into_iter().take(remove_count) {
        history.remove(&key);
    }
}

pub fn peer_page_id(session_id: &str, logical_page_idx: usize) -> u64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"omni_flow.peer_session.page.v1\0");
    hasher.update(session_id.as_bytes());
    hasher.update(b"\0");
    hasher.update(&(logical_page_idx as u64).to_le_bytes());
    let digest = hasher.finalize();
    let mut raw = [0u8; 8];
    raw.copy_from_slice(&digest.as_bytes()[..8]);
    let value = u64::from_le_bytes(raw);
    if value == 0 { 1 } else { value }
}

pub fn domain_key_from_pools(pools: &[String]) -> String {
    let mut sorted = pools.to_vec();
    sorted.sort();
    sorted.dedup();
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"omni_flow.peer_session.domain.v1\0");
    for pool in &sorted {
        hasher.update(&(pool.len() as u64).to_le_bytes());
        hasher.update(pool.as_bytes());
    }
    hasher.finalize().to_hex().as_str()[..24].to_string()
}

pub fn dirty_page_range(
    token_offset: usize,
    token_len: usize,
    page_size: usize,
) -> Result<(usize, usize)> {
    if page_size == 0 {
        return Err(DataFlowError::Invalid("peer session page_size must be positive".into()));
    }
    if token_len == 0 {
        return Ok((0, 0));
    }
    let token_end = token_offset
        .checked_add(token_len)
        .ok_or_else(|| DataFlowError::Invalid("peer session token range overflow".into()))?;
    let start_page = token_offset / page_size;
    let end_page = token_end.div_ceil(page_size);
    if end_page > PEER_SESSION_MAX_PAGES {
        return Err(DataFlowError::Invalid("peer session page range exceeds limit".into()));
    }
    Ok((start_page, end_page))
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeerParticipant {
    pub role: String,
    pub endpoint: String,
    #[serde(default)]
    pub domain_key: String,
    #[serde(default)]
    pub peer_epoch: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameter: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
}

impl PeerParticipant {
    pub fn validate(&self) -> Result<()> {
        if self.endpoint.is_empty()
            || self.endpoint.len() > 512
            || self.role.len() > 256
            || self.domain_key.len() > 256
        {
            return Err(DataFlowError::Invalid("invalid peer session participant identity".into()));
        }
        Ok(())
    }

    pub fn same_target(&self, endpoint: &str, domain_key: &str) -> bool {
        self.endpoint == endpoint
            && (self.domain_key.is_empty()
                || domain_key.is_empty()
                || self.domain_key == domain_key)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeerSessionKey {
    pub session_id: String,
    pub parameter: String,
    pub revision: String,
    pub domain_key: String,
}

impl PeerSessionKey {
    pub fn validate(&self) -> Result<()> {
        if self.session_id.is_empty()
            || self.session_id.len() > 256
            || self.parameter.is_empty()
            || self.parameter.len() > 256
            || self.revision.is_empty()
            || self.revision.len() > 256
            || self.domain_key.is_empty()
            || self.domain_key.len() > 256
        {
            return Err(DataFlowError::Invalid("invalid peer session key".into()));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PeerSyncMode {
    #[default]
    Async,
    Wait,
}

mod i128_as_string {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S>(value: &Option<i128>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match value {
            Some(number) => serializer.serialize_some(&number.to_string()),
            None => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Option<i128>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw: Option<String> = Option::deserialize(deserializer)?;
        raw.map(|text| text.parse::<i128>().map_err(serde::de::Error::custom))
            .transpose()
    }
}

mod vec_i128_as_strings {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S>(values: &Vec<i128>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let encoded: Vec<String> = values.iter().map(ToString::to_string).collect();
        encoded.serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<i128>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw: Vec<String> = Vec::deserialize(deserializer)?;
        raw.into_iter()
            .map(|text| text.parse::<i128>().map_err(serde::de::Error::custom))
            .collect()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeerSessionMeta {
    #[serde(default)]
    pub kv_len: usize,
    #[serde(default, skip_serializing_if = "Option::is_none", with = "i128_as_string")]
    pub pending_token_id: Option<i128>,
    #[serde(default, skip_serializing_if = "Option::is_none", with = "i128_as_string")]
    pub pending_token_hash: Option<i128>,
    #[serde(default)]
    pub prompt_tail_len: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tail: Option<serde_json::Map<String, Value>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tail_history: BTreeMap<String, serde_json::Map<String, Value>>,
    #[serde(default)]
    pub delta_offset: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty", with = "vec_i128_as_strings")]
    pub token_delta: Vec<i128>,
    #[serde(default, skip_serializing_if = "Vec::is_empty", with = "vec_i128_as_strings")]
    pub hash_delta: Vec<i128>,
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, Value>,
}

impl PeerSessionMeta {
    pub fn merge_from(&mut self, incoming: &PeerSessionMeta) {
        self.kv_len = incoming.kv_len;
        self.pending_token_id = incoming.pending_token_id;
        self.pending_token_hash = incoming.pending_token_hash;
        if incoming.prompt_tail.is_some() {
            self.prompt_tail_len = incoming.prompt_tail_len;
            self.prompt_tail = incoming.prompt_tail.clone();
        }
        for (position, tail) in &incoming.tail_history {
            self.tail_history.insert(position.clone(), tail.clone());
        }
        bound_tail_history(&mut self.tail_history, self.kv_len);
        if !incoming.token_delta.is_empty() {
            let offset = incoming.delta_offset;
            if offset >= self.delta_offset
                && offset - self.delta_offset <= self.token_delta.len()
            {
                self.token_delta.truncate(offset - self.delta_offset);
                self.token_delta.extend_from_slice(&incoming.token_delta);
            } else {
                self.delta_offset = offset;
                self.token_delta = incoming.token_delta.clone();
                if !incoming.hash_delta.is_empty() {
                    self.hash_delta = incoming.hash_delta.clone();
                } else {
                    self.hash_delta.clear();
                }
            }
        }
        if !incoming.hash_delta.is_empty() {
            let offset = incoming.delta_offset;
            if offset >= self.delta_offset
                && offset - self.delta_offset <= self.hash_delta.len()
            {
                self.hash_delta.truncate(offset - self.delta_offset);
                self.hash_delta.extend_from_slice(&incoming.hash_delta);
            } else if incoming.token_delta.is_empty() {
                self.delta_offset = offset;
                self.hash_delta = incoming.hash_delta.clone();
            }
        }
        if self.delta_offset <= self.kv_len {
            let max_delta = self.kv_len - self.delta_offset;
            if self.token_delta.len() > max_delta {
                self.token_delta.truncate(max_delta);
            }
            if self.hash_delta.len() > max_delta {
                self.hash_delta.truncate(max_delta);
            }
        }
        for (key, value) in &incoming.extra {
            self.extra.insert(key.clone(), value.clone());
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PeerSessionStatus {
    Active,
    Closing,
    Broken(String),
}

#[derive(Clone, Debug)]
pub struct ComponentSlots {
    pub resource: String,
    pub component: String,
    pub pool: String,
    pub rank: RankComponent,
    pub replica_key: ReplicaKey,
    pub layout_spec: LayoutSpec,
    pub page_bytes: usize,
    pub aligned_group: Option<String>,
    pub token_shard: crate::service::models::ComponentTokenShard,
    pub page_stripe: crate::service::models::PageStripe,
    pub allocations: Vec<Allocation>,
}

impl ComponentSlots {
    pub fn slot_ids(&self) -> Vec<u32> {
        self.allocations.iter().map(|allocation| allocation.slot).collect()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeerSlotComponentProjection {
    pub component: String,
    pub pool: String,
    pub rank: RankComponent,
    pub slots: Vec<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeerSessionSlotView {
    pub session_id: String,
    pub parameter: String,
    pub revision: String,
    pub domain_key: String,
    pub page_size: usize,
    pub capacity_pages: usize,
    pub capacity_tokens: usize,
    #[serde(default)]
    pub incarnation: u64,
    pub epoch: u64,
    pub committed_epoch: u64,
    pub materialized_epoch: u64,
    pub slots: Vec<u32>,
    pub page_ids: Vec<u64>,
    pub rank_slots: BTreeMap<String, Vec<u32>>,
    pub pool_slots: BTreeMap<String, Vec<u32>>,
    pub components: Vec<PeerSlotComponentProjection>,
    pub meta: PeerSessionMeta,
    pub peers: Vec<PeerParticipant>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allocation_operation: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allocation_start_page: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allocation_receipt: Option<Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeerComponentDescriptor {
    pub component: String,
    pub rank: u32,
    pub layout_id: String,
    pub layout: LayoutSpec,
    pub page_bytes: usize,
    #[serde(default, skip_serializing_if = "crate::service::models::ComponentTokenShard::is_full")]
    pub token_shard: crate::service::models::ComponentTokenShard,
    #[serde(default, skip_serializing_if = "crate::service::models::PageStripe::is_full")]
    pub page_stripe: crate::service::models::PageStripe,
}

#[derive(Clone, Debug)]
pub struct PeerComponentRange {
    pub component: String,
    pub rank: u32,
    pub layout_id: String,
    pub layout: LayoutSpec,
    pub location: Location,
    pub token_shard: crate::service::models::ComponentTokenShard,
    pub page_stripe: crate::service::models::PageStripe,
    pub allocations: Vec<Allocation>,
}

pub struct PeerSessionMutable {
    pub status: PeerSessionStatus,
    pub page_size: usize,
    pub capacity_pages: usize,
    pub components: Vec<ComponentSlots>,
    pub committed_epoch: u64,
    pub materialized_epoch: u64,
    pub active_meta: PeerSessionMeta,
    pub pending_meta: PeerSessionMeta,
    pub peers: Vec<PeerParticipant>,
    pub owners: HashSet<OwnerToken>,
    pub idle_ttl: Duration,
    pub last_activity: Instant,
    pub last_peer_check: Instant,
    pub quarantined_allocations: Vec<Allocation>,
}

fn same_allocation_slot(left: &Allocation, right: &Allocation) -> bool {
    left.location == right.location && left.slot == right.slot && left.bytes == right.bytes
}

pub struct PeerSessionRecord {
    pub key: PeerSessionKey,
    pub incarnation: u64,
    pub mutable: Mutex<PeerSessionMutable>,
    pub incoming_pull_lane: AsyncMutex<()>,
    pub async_pull_queue: Mutex<AsyncPullQueue>,
    pub state_notify: Arc<Notify>,
    pub inflight_outgoing: AtomicUsize,
    pub inflight_incoming: AtomicUsize,
    pub io_drain_notify: Arc<Notify>,
}

pub struct PendingAsyncPull {
    pub source_endpoint: String,
    pub source_epoch: u64,
    pub source_domain_key: String,
    pub source_components: Vec<PeerComponentDescriptor>,
    pub start_page: usize,
    pub end_page: usize,
    pub epoch: u64,
    pub meta: PeerSessionMeta,
    pub incoming_guard: PeerIoGuard,
    pub outgoing_guard: Option<PeerIoGuard>,
}

#[derive(Default)]
pub struct AsyncPullQueue {
    pub pending: BTreeMap<u64, PendingAsyncPull>,
    pub worker_running: bool,
}

impl PeerSessionRecord {
    pub fn new(
        key: PeerSessionKey,
        incarnation: u64,
        page_size: usize,
        components: Vec<ComponentSlots>,
        idle_ttl: Duration,
        owner: Option<OwnerToken>,
        peers: Vec<PeerParticipant>,
    ) -> Self {
        let capacity_pages = components.first().map_or(0, |entry| entry.allocations.len());
        let mut owners = HashSet::new();
        if let Some(owner_token) = owner {
            owners.insert(owner_token);
        }
        let now = Instant::now();
        Self {
            key,
            incarnation,
            mutable: Mutex::new(PeerSessionMutable {
                status: PeerSessionStatus::Active,
                page_size,
                capacity_pages,
                components,
                committed_epoch: 0,
                materialized_epoch: 0,
                active_meta: PeerSessionMeta::default(),
                pending_meta: PeerSessionMeta::default(),
                peers,
                owners,
                idle_ttl,
                last_activity: now,
                last_peer_check: now,
                quarantined_allocations: Vec::new(),
            }),
            incoming_pull_lane: AsyncMutex::new(()),
            async_pull_queue: Mutex::new(AsyncPullQueue::default()),
            state_notify: Arc::new(Notify::new()),
            inflight_outgoing: AtomicUsize::new(0),
            inflight_incoming: AtomicUsize::new(0),
            io_drain_notify: Arc::new(Notify::new()),
        }
    }

    pub fn begin_outgoing_io(self: &Arc<Self>) -> Result<PeerIoGuard> {
        {
            let guard = self.mutable.lock();
            match &guard.status {
                PeerSessionStatus::Active => {}
                PeerSessionStatus::Closing => return Err(DataFlowError::Cancelled),
                PeerSessionStatus::Broken(reason) => {
                    return Err(DataFlowError::Transfer(format!(
                        "peer session broken: {reason}"
                    )));
                }
            }
        }
        self.inflight_outgoing.fetch_add(1, Ordering::AcqRel);
        Ok(PeerIoGuard {
            record: self.clone(),
            outgoing: true,
        })
    }

    pub fn begin_incoming_io(self: &Arc<Self>) -> Result<PeerIoGuard> {
        {
            let guard = self.mutable.lock();
            match &guard.status {
                PeerSessionStatus::Active => {}
                PeerSessionStatus::Closing => return Err(DataFlowError::Cancelled),
                PeerSessionStatus::Broken(reason) => {
                    return Err(DataFlowError::Transfer(format!(
                        "peer session broken: {reason}"
                    )));
                }
            }
        }
        self.inflight_incoming.fetch_add(1, Ordering::AcqRel);
        Ok(PeerIoGuard {
            record: self.clone(),
            outgoing: false,
        })
    }

    pub fn inflight_total(&self) -> usize {
        self.inflight_outgoing.load(Ordering::Acquire)
            + self.inflight_incoming.load(Ordering::Acquire)
    }

    pub async fn wait_io_drained(&self) {
        loop {
            let notified = self.io_drain_notify.notified();
            let mut notified = std::pin::pin!(notified);
            notified.as_mut().enable();
            if self.inflight_total() == 0 {
                return;
            }
            notified.await;
        }
    }

    pub async fn wait_io_drained_timeout(&self, timeout: Duration) -> Result<()> {
        let started = Instant::now();
        loop {
            let notified = self.io_drain_notify.notified();
            let mut notified = std::pin::pin!(notified);
            notified.as_mut().enable();
            if self.inflight_total() == 0 {
                return Ok(());
            }
            let remaining = timeout.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                return Err(DataFlowError::Busy(format!(
                    "peer session timed out after {timeout:?} waiting for {} in-flight IO(s) to drain",
                    self.inflight_total()
                )));
            }
            let _ = omni_native_runtime::io::timeout_future(remaining, notified)?.await;
        }
    }

    pub async fn wait_outgoing_drained(&self) {
        let _ = self.wait_outgoing_drained_timeout(None).await;
    }

    pub async fn wait_outgoing_drained_timeout(&self, timeout: Option<Duration>) -> Result<()> {
        self.wait_outgoing_drained_with_scope(timeout, None).await
    }

    pub async fn wait_outgoing_drained_with_scope(
        &self,
        timeout: Option<Duration>,
        scope: Option<&Arc<crate::lifecycle::RequestScope>>,
    ) -> Result<()> {
        let started = Instant::now();
        loop {
            if let Some(scope) = scope {
                scope.check()?;
            }
            let notified = self.io_drain_notify.notified();
            let mut notified = std::pin::pin!(notified);
            notified.as_mut().enable();
            if self.inflight_outgoing.load(Ordering::Acquire) == 0 {
                return Ok(());
            }
            let wait_slice = match (timeout, scope) {
                (Some(limit), _) => {
                    let remaining = limit.saturating_sub(started.elapsed());
                    if remaining.is_zero() {
                        return Err(DataFlowError::Busy(
                            "peer session timed out waiting for outgoing remote reads to drain".into(),
                        ));
                    }
                    if scope.is_some() {
                        Some(remaining.min(Duration::from_millis(50)))
                    } else {
                        Some(remaining)
                    }
                }
                (None, Some(_)) => Some(Duration::from_millis(50)),
                (None, None) => None,
            };
            if let Some(slice) = wait_slice {
                let _ = omni_native_runtime::io::timeout_future(slice, notified)?.await;
            } else {
                notified.await;
            }
        }
    }

    pub async fn wait_materialized(&self, min_epoch: u64, timeout: Option<Duration>) -> Result<u64> {
        self.wait_materialized_with_scope(min_epoch, timeout, None).await
    }

    pub async fn wait_materialized_with_scope(
        &self,
        min_epoch: u64,
        timeout: Option<Duration>,
        scope: Option<&Arc<crate::lifecycle::RequestScope>>,
    ) -> Result<u64> {
        let started = Instant::now();
        loop {
            if let Some(scope) = scope {
                scope.check()?;
            }
            let notified = self.state_notify.notified();
            let mut notified = std::pin::pin!(notified);
            notified.as_mut().enable();
            {
                let mut guard = self.mutable.lock();
                guard.last_activity = Instant::now();
                match &guard.status {
                    PeerSessionStatus::Active => {
                        let target_epoch = min_epoch.max(guard.committed_epoch);
                        if guard.materialized_epoch >= target_epoch {
                            return Ok(guard.materialized_epoch);
                        }
                    }
                    PeerSessionStatus::Closing => return Err(DataFlowError::Cancelled),
                    PeerSessionStatus::Broken(reason) => {
                        return Err(DataFlowError::Transfer(format!(
                            "peer session broken while waiting for epoch {min_epoch}: {reason}"
                        )));
                    }
                }
            }
            let wait_slice = match (timeout, scope) {
                (Some(limit), _) => {
                    let remaining = limit.saturating_sub(started.elapsed());
                    if remaining.is_zero() {
                        return Err(DataFlowError::Busy(format!(
                            "peer session acquire timed out waiting for epoch {min_epoch}"
                        )));
                    }
                    if scope.is_some() {
                        Some(remaining.min(Duration::from_millis(50)))
                    } else {
                        Some(remaining)
                    }
                }
                (None, Some(_)) => Some(Duration::from_millis(50)),
                (None, None) => None,
            };
            if let Some(slice) = wait_slice {
                let _ = omni_native_runtime::io::timeout_future(slice, notified)?.await;
            } else {
                notified.await;
            }
        }
    }

    pub fn snapshot_view(&self) -> Result<PeerSessionSlotView> {
        self.snapshot_view_with_known_epoch(None, None)
    }

    pub fn snapshot_view_with_known_epoch(
        &self,
        known_epoch: Option<u64>,
        known_incarnation: Option<u64>,
    ) -> Result<PeerSessionSlotView> {
        self.snapshot_view_with_known_epoch_and_options(known_epoch, known_incarnation, false)
    }

    pub fn snapshot_view_with_known_epoch_and_options(
        &self,
        known_epoch: Option<u64>,
        known_incarnation: Option<u64>,
        omit_slot_projections: bool,
    ) -> Result<PeerSessionSlotView> {
        let guard = self.mutable.lock();
        match &guard.status {
            PeerSessionStatus::Active => {}
            PeerSessionStatus::Closing => return Err(DataFlowError::Cancelled),
            PeerSessionStatus::Broken(reason) => {
                return Err(DataFlowError::Transfer(format!(
                    "peer session broken: {reason}"
                )));
            }
        }
        let primary_slots = guard
            .components
            .first()
            .map(ComponentSlots::slot_ids)
            .unwrap_or_default();
        let page_ids = (0..guard.capacity_pages)
            .map(|page_idx| peer_page_id(&self.key.session_id, page_idx))
            .collect();
        let mut rank_slots = BTreeMap::new();
        let mut pool_slots = BTreeMap::new();
        let mut components = if omit_slot_projections {
            Vec::new()
        } else {
            Vec::with_capacity(guard.components.len())
        };
        if !omit_slot_projections {
            for component in &guard.components {
                let slot_ids = component.slot_ids();
                rank_slots
                    .entry(component.rank.rank.to_string())
                    .or_insert_with(|| slot_ids.clone());
                pool_slots.insert(component.pool.clone(), slot_ids.clone());
                components.push(PeerSlotComponentProjection {
                    component: component.component.clone(),
                    pool: component.pool.clone(),
                    rank: component.rank.clone(),
                    slots: slot_ids,
                });
            }
        }
        let current_epoch = guard.materialized_epoch.max(guard.committed_epoch);
        let same_incarnation = known_incarnation.is_none_or(|inc| inc == self.incarnation);
        let meta = if same_incarnation
            && known_epoch.is_some_and(|known| known > 0 && known >= current_epoch)
        {
            PeerSessionMeta {
                kv_len: guard.active_meta.kv_len,
                pending_token_id: guard.active_meta.pending_token_id,
                pending_token_hash: guard.active_meta.pending_token_hash,
                prompt_tail_len: guard.active_meta.prompt_tail_len,
                prompt_tail: guard.active_meta.prompt_tail.clone(),
                tail_history: guard.active_meta.tail_history.clone(),
                delta_offset: 0,
                token_delta: Vec::new(),
                hash_delta: Vec::new(),
                extra: guard.active_meta.extra.clone(),
            }
        } else {
            guard.active_meta.clone()
        };
        Ok(PeerSessionSlotView {
            session_id: self.key.session_id.clone(),
            parameter: self.key.parameter.clone(),
            revision: self.key.revision.clone(),
            domain_key: self.key.domain_key.clone(),
            page_size: guard.page_size,
            capacity_pages: guard.capacity_pages,
            capacity_tokens: guard.capacity_pages.saturating_mul(guard.page_size),
            incarnation: self.incarnation,
            epoch: current_epoch,
            committed_epoch: guard.committed_epoch,
            materialized_epoch: guard.materialized_epoch,
            slots: primary_slots,
            page_ids,
            rank_slots,
            pool_slots,
            components,
            meta,
            peers: guard.peers.clone(),
            allocation_operation: None,
            allocation_start_page: None,
            allocation_receipt: None,
        })
    }

    pub fn component_descriptors(&self) -> Result<Vec<PeerComponentDescriptor>> {
        let guard = self.mutable.lock();
        match &guard.status {
            PeerSessionStatus::Active => {}
            PeerSessionStatus::Closing => return Err(DataFlowError::Cancelled),
            PeerSessionStatus::Broken(reason) => {
                return Err(DataFlowError::Transfer(format!(
                    "peer session broken: {reason}"
                )));
            }
        }
        Ok(guard
            .components
            .iter()
            .map(|component| PeerComponentDescriptor {
                component: component.component.clone(),
                rank: component.rank.rank,
                layout_id: component.replica_key.layout.clone(),
                layout: component.layout_spec.clone(),
                page_bytes: component.page_bytes,
                token_shard: component.token_shard.clone(),
                page_stripe: component.page_stripe,
            })
            .collect())
    }

    pub fn mark_closing_or_broken(
        &self,
        broken_reason: Option<String>,
    ) -> (bool, Vec<PeerParticipant>) {
        let mut guard = self.mutable.lock();
        let was_active = matches!(guard.status, PeerSessionStatus::Active);
        if let Some(reason) = broken_reason {
            if !matches!(guard.status, PeerSessionStatus::Broken(_)) {
                guard.status = PeerSessionStatus::Broken(reason);
            }
        } else if matches!(guard.status, PeerSessionStatus::Active) {
            guard.status = PeerSessionStatus::Closing;
        }
        let peers = guard.peers.clone();
        drop(guard);
        self.state_notify.notify_waiters();
        (was_active, peers)
    }

    pub fn take_all_allocations(&self) -> Vec<Allocation> {
        let mut guard = self.mutable.lock();
        let mut allocations = Vec::new();
        for component in &mut guard.components {
            allocations.append(&mut component.allocations);
        }
        guard.capacity_pages = 0;
        if !guard.quarantined_allocations.is_empty() {
            let quarantined = &guard.quarantined_allocations;
            allocations.retain(|alloc| !quarantined.iter().any(|q| same_allocation_slot(q, alloc)));
        }
        allocations
    }

    pub fn truncate_capacity(&self, keep_pages: usize) -> Vec<Allocation> {
        let mut guard = self.mutable.lock();
        if keep_pages >= guard.capacity_pages {
            return Vec::new();
        }
        let mut excess = Vec::new();
        for component in &mut guard.components {
            if component.allocations.len() > keep_pages {
                excess.extend(component.allocations.drain(keep_pages..));
            }
        }
        guard.capacity_pages = keep_pages;
        guard.last_activity = Instant::now();
        excess
    }

    pub fn retain_quarantined(&self, allocations: Vec<Allocation>) {
        let mut guard = self.mutable.lock();
        guard.quarantined_allocations.extend(allocations);
    }

    pub fn take_quarantined_allocations(&self) -> Vec<Allocation> {
        let mut guard = self.mutable.lock();
        std::mem::take(&mut guard.quarantined_allocations)
    }

    pub fn is_active(&self) -> bool {
        matches!(self.mutable.lock().status, PeerSessionStatus::Active)
    }

    pub fn touch(&self, owner: Option<OwnerToken>, ttl_ms: Option<u64>) {
        let mut guard = self.mutable.lock();
        guard.last_activity = Instant::now();
        if let Some(owner_token) = owner {
            guard.owners.insert(owner_token);
        }
        if let Some(ms) = ttl_ms {
            let bounded = ms.clamp(PEER_SESSION_MIN_TTL_MS, PEER_SESSION_MAX_TTL_MS);
            guard.idle_ttl = Duration::from_millis(bounded);
        }
    }

    pub fn merge_peers(&self, incoming: &[PeerParticipant]) {
        let mut guard = self.mutable.lock();
        for candidate in incoming {
            if let Some(existing) = guard
                .peers
                .iter_mut()
                .find(|peer| peer.same_target(&candidate.endpoint, &candidate.domain_key))
            {
                if candidate.peer_epoch != 0 {
                    existing.peer_epoch = candidate.peer_epoch;
                }
                if !candidate.domain_key.is_empty() {
                    existing.domain_key = candidate.domain_key.clone();
                }
                if !candidate.role.is_empty() {
                    existing.role = candidate.role.clone();
                }
                if candidate.parameter.is_some() {
                    existing.parameter = candidate.parameter.clone();
                }
                if candidate.revision.is_some() {
                    existing.revision = candidate.revision.clone();
                }
            } else if guard.peers.len() < PEER_SESSION_MAX_PEERS {
                guard.peers.push(candidate.clone());
            }
        }
    }

    pub fn allocations_for_range(
        &self,
        start_page: usize,
        end_page: usize,
    ) -> Result<Vec<PeerComponentRange>> {
        let guard = self.mutable.lock();
        match &guard.status {
            PeerSessionStatus::Active => {}
            PeerSessionStatus::Closing => return Err(DataFlowError::Cancelled),
            PeerSessionStatus::Broken(reason) => {
                return Err(DataFlowError::Transfer(format!(
                    "peer session broken: {reason}"
                )));
            }
        }
        if end_page > guard.capacity_pages {
            return Err(DataFlowError::Stale(format!(
                "peer session page range {start_page}..{end_page} exceeds capacity {}",
                guard.capacity_pages
            )));
        }
        let mut out = Vec::with_capacity(guard.components.len());
        for component in &guard.components {
            out.push(PeerComponentRange {
                component: component.component.clone(),
                rank: component.rank.rank,
                layout_id: component.replica_key.layout.clone(),
                layout: component.layout_spec.clone(),
                location: component.replica_key.location.clone(),
                token_shard: component.token_shard.clone(),
                page_stripe: component.page_stripe,
                allocations: component.allocations[start_page..end_page].to_vec(),
            });
        }
        Ok(out)
    }
}

pub struct PeerIoGuard {
    record: Arc<PeerSessionRecord>,
    outgoing: bool,
}

impl Drop for PeerIoGuard {
    fn drop(&mut self) {
        if self.outgoing {
            self.record.inflight_outgoing.fetch_sub(1, Ordering::AcqRel);
        } else {
            self.record.inflight_incoming.fetch_sub(1, Ordering::AcqRel);
        }
        self.record.io_drain_notify.notify_waiters();
    }
}

const MAX_PEER_SUBSCRIBER_ENTRIES: usize = 16_384;

#[derive(Default)]
struct RegistryState {
    sessions: HashMap<PeerSessionKey, Arc<PeerSessionRecord>>,
    owner_index: HashMap<OwnerToken, BTreeSet<PeerSessionKey>>,
    subscribers: HashMap<(String, String, String), Vec<PeerParticipant>>,
    subscriber_order: std::collections::VecDeque<(String, String, String)>,
    handoff_roles: HashMap<(String, String, String), HashMap<(OwnerToken, u64), Vec<String>>>,
    handoff_by_request: HashMap<(OwnerToken, u64), Vec<(String, String, String)>>,
    handoff_by_owner: HashMap<OwnerToken, BTreeSet<u64>>,
    pressure_waiters: HashMap<Location, usize>,
    pressure_busy_at: HashMap<Location, Instant>,
}

pub struct PeerSessionRegistry {
    state: Mutex<RegistryState>,
    epoch_counter: AtomicU64,
    incarnation_counter: AtomicU64,
    explicit_subscriber_routing: AtomicBool,
}

impl Default for PeerSessionRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl PeerSessionRegistry {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(RegistryState::default()),
            epoch_counter: AtomicU64::new(1),
            incarnation_counter: AtomicU64::new(1),
            explicit_subscriber_routing: AtomicBool::new(false),
        }
    }

    pub fn next_incarnation(&self) -> u64 {
        self.incarnation_counter.fetch_add(1, Ordering::AcqRel)
    }

    pub fn next_epoch(&self, floor: u64) -> u64 {
        loop {
            let current = self.epoch_counter.load(Ordering::Acquire);
            let next = current.max(floor).saturating_add(1);
            if self
                .epoch_counter
                .compare_exchange(current, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return next;
            }
        }
    }

    pub fn has_explicit_subscriber_routing(&self) -> bool {
        self.explicit_subscriber_routing.load(Ordering::Acquire)
    }

    pub fn register_subscribers_for_request(
        &self,
        owner: OwnerToken,
        request: u64,
        session_id: &str,
        parameter: &str,
        revision: &str,
        local_endpoint: &str,
        peers: Vec<PeerParticipant>,
        mut foreground_handoff_roles: Vec<String>,
    ) -> Result<()> {
        self.explicit_subscriber_routing.store(true, Ordering::Release);
        if peers.is_empty() && foreground_handoff_roles.is_empty() && parameter == "__routing__" {
            return Ok(());
        }
        foreground_handoff_roles.retain(|role| !role.is_empty());
        foreground_handoff_roles.sort_unstable();
        foreground_handoff_roles.dedup();
        self.register_subscribers(session_id, parameter, revision, local_endpoint, peers)?;
        let mut state = self.state.lock();
        let sub_key = (session_id.to_owned(), parameter.to_owned(), revision.to_owned());
        let req_key = (owner, request);
        if foreground_handoff_roles.is_empty() {
            if let Some(entries) = state.handoff_roles.get_mut(&sub_key) {
                entries.remove(&req_key);
                if entries.is_empty() {
                    state.handoff_roles.remove(&sub_key);
                }
            }
        } else {
            state
                .handoff_roles
                .entry(sub_key.clone())
                .or_default()
                .insert(req_key, foreground_handoff_roles);
            let tracked = state.handoff_by_request.entry(req_key).or_default();
            if !tracked.contains(&sub_key) {
                tracked.push(sub_key);
            }
            state.handoff_by_owner.entry(owner).or_default().insert(request);
        }
        Ok(())
    }

    pub fn foreground_handoff_roles(
        &self,
        session_id: &str,
        parameter: &str,
        revision: &str,
    ) -> Vec<String> {
        let state = self.state.lock();
        let Some(entries) = state.handoff_roles.get(&(
            session_id.to_owned(),
            parameter.to_owned(),
            revision.to_owned(),
        )) else {
            return Vec::new();
        };
        let mut roles: Vec<String> = Vec::new();
        for req_roles in entries.values() {
            for role in req_roles {
                if !roles.contains(role) {
                    roles.push(role.clone());
                }
            }
        }
        roles
    }

    pub fn foreground_handoff_roles_for_request(
        &self,
        owner: OwnerToken,
        request: u64,
        session_id: &str,
        parameter: &str,
        revision: &str,
    ) -> Vec<String> {
        let state = self.state.lock();
        let mut roles: Vec<String> = Vec::new();
        if let Some(entries) = state.handoff_roles.get(&(
            session_id.to_owned(),
            parameter.to_owned(),
            revision.to_owned(),
        )) {
            for req_roles in entries.values() {
                for role in req_roles {
                    if !roles.contains(role) {
                        roles.push(role.clone());
                    }
                }
            }
        }
        if !roles.is_empty() {
            return roles;
        }
        let req_key = (owner, request);
        if let Some(sub_keys) = state.handoff_by_request.get(&req_key) {
            for sub_key in sub_keys {
                if sub_key.0 != session_id {
                    continue;
                }
                if let Some(req_roles) = state.handoff_roles.get(sub_key).and_then(|entries| entries.get(&req_key)) {
                    for role in req_roles {
                        if !roles.contains(role) {
                            roles.push(role.clone());
                        }
                    }
                }
            }
        }
        roles
    }

    pub fn release_request_handoffs(&self, owner: OwnerToken, request: u64) {
        let mut state = self.state.lock();
        let req_key = (owner, request);
        if let Some(sub_keys) = state.handoff_by_request.remove(&req_key) {
            for sub_key in sub_keys {
                if let Some(entries) = state.handoff_roles.get_mut(&sub_key) {
                    entries.remove(&req_key);
                    if entries.is_empty() {
                        state.handoff_roles.remove(&sub_key);
                    }
                }
            }
        }
        if let Some(reqs) = state.handoff_by_owner.get_mut(&owner) {
            reqs.remove(&request);
            if reqs.is_empty() {
                state.handoff_by_owner.remove(&owner);
            }
        }
    }

    pub fn release_owner_handoffs(&self, owner: OwnerToken) {
        let mut state = self.state.lock();
        let Some(requests) = state.handoff_by_owner.remove(&owner) else {
            return;
        };
        for request in requests {
            let req_key = (owner, request);
            if let Some(sub_keys) = state.handoff_by_request.remove(&req_key) {
                for sub_key in sub_keys {
                    if let Some(entries) = state.handoff_roles.get_mut(&sub_key) {
                        entries.remove(&req_key);
                        if entries.is_empty() {
                            state.handoff_roles.remove(&sub_key);
                        }
                    }
                }
            }
        }
    }

    pub fn register_subscribers(
        &self,
        session_id: &str,
        parameter: &str,
        revision: &str,
        local_endpoint: &str,
        peers: Vec<PeerParticipant>,
    ) -> Result<()> {
        if session_id.is_empty()
            || session_id.len() > 256
            || parameter.is_empty()
            || revision.is_empty()
            || peers.len() > PEER_SESSION_MAX_PEERS
        {
            return Err(DataFlowError::Invalid("invalid peer session subscriber registration".into()));
        }
        for peer in &peers {
            peer.validate()?;
        }
        let mut state = self.state.lock();
        let sub_key = (session_id.to_owned(), parameter.to_owned(), revision.to_owned());
        let is_new = !state.subscribers.contains_key(&sub_key);
        state.subscribers.insert(sub_key.clone(), peers.clone());
        if is_new {
            state.subscriber_order.push_back(sub_key);
            while state.subscribers.len() > MAX_PEER_SUBSCRIBER_ENTRIES {
                let Some(oldest) = state.subscriber_order.pop_front() else { break };
                let active = state.sessions.keys().any(|key| {
                    key.session_id == oldest.0 && key.parameter == oldest.1 && key.revision == oldest.2
                });
                if !active {
                    state.subscribers.remove(&oldest);
                }
            }
        }
        for (key, record) in &state.sessions {
            if key.session_id == session_id
                && key.parameter == parameter
                && key.revision == revision
            {
                let filtered: Vec<PeerParticipant> = peers
                    .iter()
                    .filter(|peer| {
                        !(peer.endpoint == local_endpoint
                            && (peer.domain_key.is_empty() || peer.domain_key == key.domain_key))
                    })
                    .cloned()
                    .collect();
                if !filtered.is_empty() {
                    record.merge_peers(&filtered);
                }
            }
        }
        Ok(())
    }

    pub fn subscribers(
        &self,
        session_id: &str,
        parameter: &str,
        revision: &str,
    ) -> Vec<PeerParticipant> {
        let state = self.state.lock();
        state
            .subscribers
            .get(&(session_id.to_owned(), parameter.to_owned(), revision.to_owned()))
            .cloned()
            .unwrap_or_default()
    }

    pub fn get(&self, key: &PeerSessionKey) -> Option<Arc<PeerSessionRecord>> {
        self.state.lock().sessions.get(key).cloned()
    }

    pub fn find_by_session(
        &self,
        session_id: &str,
        parameter: &str,
        revision: &str,
        domain_key: Option<&str>,
    ) -> Vec<Arc<PeerSessionRecord>> {
        let state = self.state.lock();
        state
            .sessions
            .iter()
            .filter(|(key, _)| {
                key.session_id == session_id
                    && key.parameter == parameter
                    && key.revision == revision
                    && domain_key.is_none_or(|wanted| wanted.is_empty() || key.domain_key == wanted)
            })
            .map(|(_, record)| record.clone())
            .collect()
    }

    pub fn insert_or_get(
        &self,
        record: Arc<PeerSessionRecord>,
        owner: Option<OwnerToken>,
    ) -> (Arc<PeerSessionRecord>, bool) {
        let mut state = self.state.lock();
        let key = record.key.clone();
        if let Some(existing) = state.sessions.get(&key).cloned() {
            if let Some(owner_token) = owner {
                state.owner_index.entry(owner_token).or_default().insert(key);
                existing.touch(Some(owner_token), None);
            }
            return (existing, false);
        }
        if let Some(owner_token) = owner {
            state
                .owner_index
                .entry(owner_token)
                .or_default()
                .insert(key.clone());
        }
        state.sessions.insert(key, record.clone());
        (record, true)
    }

    pub fn bind_owner(&self, key: &PeerSessionKey, owner: OwnerToken) {
        let mut state = self.state.lock();
        if let Some(record) = state.sessions.get(key) {
            record.touch(Some(owner), None);
            state.owner_index.entry(owner).or_default().insert(key.clone());
        }
    }

    pub fn remove(&self, key: &PeerSessionKey) -> Option<Arc<PeerSessionRecord>> {
        let mut state = self.state.lock();
        let removed = state.sessions.remove(key);
        if let Some(record) = &removed {
            let owners: Vec<OwnerToken> = record.mutable.lock().owners.iter().copied().collect();
            for owner in owners {
                if let Some(keys) = state.owner_index.get_mut(&owner) {
                    keys.remove(key);
                    if keys.is_empty() {
                        state.owner_index.remove(&owner);
                    }
                }
            }
            let still_has_session = state.sessions.keys().any(|other| {
                other.session_id == key.session_id
                    && other.parameter == key.parameter
                    && other.revision == key.revision
            });
            if !still_has_session {
                state.subscribers.remove(&(
                    key.session_id.clone(),
                    key.parameter.clone(),
                    key.revision.clone(),
                ));
            }
        }
        removed
    }

    pub fn take_owner_sessions(&self, owner: OwnerToken) -> Vec<PeerSessionKey> {
        let mut state = self.state.lock();
        state
            .owner_index
            .remove(&owner)
            .map(|keys| keys.into_iter().collect())
            .unwrap_or_default()
    }

    pub fn all_records(&self) -> Vec<Arc<PeerSessionRecord>> {
        self.state.lock().sessions.values().cloned().collect()
    }

    pub fn active_count(&self) -> usize {
        self.state.lock().sessions.len()
    }

    pub fn begin_capacity_pressure(&self, locations: &[Location]) {
        if locations.is_empty() {
            return;
        }
        let now = Instant::now();
        let mut state = self.state.lock();
        for location in locations {
            *state.pressure_waiters.entry(location.clone()).or_insert(0) += 1;
            state.pressure_busy_at.insert(location.clone(), now);
        }
    }

    pub fn end_capacity_pressure(&self, locations: &[Location], keep_busy_signal: bool) {
        if locations.is_empty() {
            return;
        }
        let now = Instant::now();
        let mut state = self.state.lock();
        for location in locations {
            if let Some(count) = state.pressure_waiters.get_mut(location) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    state.pressure_waiters.remove(location);
                }
            }
            if keep_busy_signal {
                state.pressure_busy_at.insert(location.clone(), now);
            }
        }
    }

    pub fn record_capacity_pressure(&self, locations: &[Location]) {
        if locations.is_empty() {
            return;
        }
        let now = Instant::now();
        let mut state = self.state.lock();
        for location in locations {
            state.pressure_busy_at.insert(location.clone(), now);
        }
    }

    pub fn capacity_pressure(
        &self,
        locations: &HashSet<Location>,
        recovery: Duration,
    ) -> Vec<Location> {
        if locations.is_empty() {
            return Vec::new();
        }
        let state = self.state.lock();
        let mut blocked = HashSet::new();
        for (location, count) in &state.pressure_waiters {
            if *count > 0 && locations.contains(location) {
                blocked.insert(location.clone());
            }
        }
        for (location, busy_at) in &state.pressure_busy_at {
            if busy_at.elapsed() < recovery && locations.contains(location) {
                blocked.insert(location.clone());
            }
        }
        blocked.into_iter().collect()
    }

    pub fn has_active_capacity_pressure(&self, locations: &HashSet<Location>) -> bool {
        if locations.is_empty() {
            return false;
        }
        let state = self.state.lock();
        state
            .pressure_waiters
            .iter()
            .any(|(location, count)| *count > 0 && locations.contains(location))
    }

    pub fn expired_keys(&self, now: Instant) -> Vec<PeerSessionKey> {
        let state = self.state.lock();
        let mut expired = Vec::new();
        for (key, record) in &state.sessions {
            let guard = record.mutable.lock();
            if now.duration_since(guard.last_activity) >= guard.idle_ttl {
                expired.push(key.clone());
            }
        }
        expired
    }

    pub fn sessions_for_remote_endpoint(
        &self,
        endpoint: &str,
        observed_epoch: Option<u64>,
    ) -> Vec<PeerSessionKey> {
        let state = self.state.lock();
        let mut affected = Vec::new();
        for (key, record) in &state.sessions {
            let guard = record.mutable.lock();
            let matched = guard.peers.iter().any(|peer| {
                peer.endpoint == endpoint
                    && observed_epoch.is_none_or(|epoch| peer.peer_epoch != 0 && peer.peer_epoch != epoch)
            });
            if matched {
                affected.push(key.clone());
            }
        }
        affected
    }

    /// Return all active peer session keys holding physical allocations on any
    /// pool location in `locations` (used during role conversion / pool retirement).
    pub fn sessions_using_locations(&self, locations: &[Location]) -> Vec<PeerSessionKey> {
        if locations.is_empty() {
            return Vec::new();
        }
        let target: HashSet<&Location> = locations.iter().collect();
        let state = self.state.lock();
        let mut affected = Vec::new();
        for (key, record) in &state.sessions {
            let guard = record.mutable.lock();
            let uses_target = guard
                .components
                .iter()
                .any(|comp| target.contains(&comp.replica_key.location) || comp.allocations.iter().any(|alloc| target.contains(&alloc.location)));
            if uses_target {
                affected.push(key.clone());
            }
        }
        affected
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peer_page_id_is_deterministic_and_distinct() {
        let page_zero = peer_page_id("session-a", 0);
        let page_zero_again = peer_page_id("session-a", 0);
        let page_one = peer_page_id("session-a", 1);
        let other_session = peer_page_id("session-b", 0);
        assert_eq!(page_zero, page_zero_again);
        assert_ne!(page_zero, 0);
        assert_ne!(page_zero, page_one);
        assert_ne!(page_zero, other_session);
    }

    #[test]
    fn dirty_page_range_handles_partial_and_aligned_spans() {
        assert_eq!(dirty_page_range(0, 0, 128).unwrap(), (0, 0));
        assert_eq!(dirty_page_range(0, 1, 128).unwrap(), (0, 1));
        assert_eq!(dirty_page_range(0, 128, 128).unwrap(), (0, 1));
        assert_eq!(dirty_page_range(0, 129, 128).unwrap(), (0, 2));
        assert_eq!(dirty_page_range(127, 2, 128).unwrap(), (0, 2));
        assert_eq!(dirty_page_range(128, 256, 128).unwrap(), (1, 3));
        assert!(dirty_page_range(0, 1, 0).is_err());
    }

    #[test]
    fn meta_merge_supports_append_and_truncation() {
        let mut state = PeerSessionMeta::default();
        state.merge_from(&PeerSessionMeta {
            kv_len: 4,
            delta_offset: 0,
            token_delta: vec![10, 11, 12, 13],
            hash_delta: vec![100, 101, 102, 103],
            ..Default::default()
        });
        assert_eq!(state.token_delta, vec![10, 11, 12, 13]);
        state.merge_from(&PeerSessionMeta {
            kv_len: 3,
            delta_offset: 2,
            token_delta: vec![99],
            hash_delta: vec![199],
            ..Default::default()
        });
        assert_eq!(state.kv_len, 3);
        assert_eq!(state.token_delta, vec![10, 11, 99]);
        assert_eq!(state.hash_delta, vec![100, 101, 199]);
    }

    #[test]
    fn meta_merge_caps_tail_history_to_recent_entries() {
        let mut state = PeerSessionMeta::default();
        for step in 1..=10usize {
            let mut tail_history = BTreeMap::new();
            let mut entry = serde_json::Map::new();
            entry.insert("step".into(), Value::from(step));
            tail_history.insert((step * 8).to_string(), entry);
            state.merge_from(&PeerSessionMeta {
                kv_len: step * 8,
                tail_history,
                ..Default::default()
            });
        }
        assert_eq!(state.tail_history.len(), PEER_SESSION_MAX_TAIL_HISTORY);
        let keys: Vec<usize> = state
            .tail_history
            .keys()
            .map(|k| k.parse::<usize>().unwrap())
            .collect();
        assert_eq!(keys.iter().copied().min(), Some(56));
        assert_eq!(keys.iter().copied().max(), Some(80));
    }

    #[test]
    fn meta_merge_preserves_existing_prompt_tail_and_extra_during_lightweight_intermediate_sync() {
        let mut state = PeerSessionMeta::default();
        let mut initial_tail = serde_json::Map::new();
        initial_tail.insert("pos".into(), Value::from(16));
        let mut initial_extra = serde_json::Map::new();
        initial_extra.insert("prompt_hook_metadata".into(), serde_json::json!({"k": "v"}));
        state.merge_from(&PeerSessionMeta {
            kv_len: 16,
            prompt_tail_len: 16,
            prompt_tail: Some(initial_tail.clone()),
            delta_offset: 0,
            token_delta: vec![1; 16],
            hash_delta: vec![10; 16],
            extra: initial_extra,
            ..Default::default()
        });
        // Lightweight full-page sync omits prompt_tail, tail_history, extra.
        state.merge_from(&PeerSessionMeta {
            kv_len: 128,
            delta_offset: 16,
            token_delta: vec![2; 112],
            hash_delta: vec![20; 112],
            ..Default::default()
        });
        assert_eq!(state.kv_len, 128);
        assert_eq!(state.prompt_tail_len, 16);
        assert_eq!(state.prompt_tail, Some(initial_tail));
        assert_eq!(state.extra.get("prompt_hook_metadata"), Some(&serde_json::json!({"k": "v"})));
        assert_eq!(state.token_delta.len(), 128);
    }

    #[test]
    fn wait_outgoing_drained_timeout_bounds_stalled_export() {
        omni_native_runtime::task::block_on(async {
            let record = Arc::new(PeerSessionRecord::new(
                PeerSessionKey {
                    session_id: "s1".into(),
                    parameter: "kv".into(),
                    revision: "r1".into(),
                    domain_key: "d1".into(),
                },
                1,
                16,
                vec![],
                Duration::from_secs(30),
                None,
                vec![],
            ));
            let _guard = record.begin_outgoing_io().unwrap();
            let started = Instant::now();
            let err = record
                .wait_outgoing_drained_timeout(Some(Duration::from_millis(60)))
                .await
                .expect_err("stalled outgoing read must time out instead of hanging forever");
            let elapsed = started.elapsed();
            assert!(matches!(err, DataFlowError::Busy(_)), "expected Busy, got {err:?}");
            assert!(elapsed >= Duration::from_millis(50) && elapsed < Duration::from_secs(2), "unexpected elapsed: {elapsed:?}");
        });
    }

    #[test]
    fn wait_io_drained_timeout_bounds_stalled_io_and_sessions_using_locations_matches_retiring_pools() {
        omni_native_runtime::task::block_on(async {
            let loc_a = Location {
                endpoint: "mm-a".into(),
                epoch: 1,
                pool: "gpu-0".into(),
                storage: crate::memory::StorageMedium::Host { numa: None, pinned: false },
            };
            let loc_b = Location {
                endpoint: "mm-a".into(),
                epoch: 1,
                pool: "gpu-1".into(),
                storage: crate::memory::StorageMedium::Host { numa: None, pinned: false },
            };
            let reg = PeerSessionRegistry::new();
            let key_a = PeerSessionKey {
                session_id: "sess-a".into(),
                parameter: "kv".into(),
                revision: "r1".into(),
                domain_key: "d0".into(),
            };
            let spec = LayoutSpec {
                version: 2,
                sub_axes: vec![vec!["k".into()]],
                slice_axes: vec![vec!["h0".into()]],
                tensor: crate::core::layout::TensorSchema {
                    page_size: 16,
                    mid_shape: vec![],
                    post_shape: vec![2],
                    dtype: crate::core::layout::DType::Bf16,
                    dummy_prefix_rows: 0,
                    sliding_window: None,
                },
                codec: crate::core::layout::Codec::L1Block {},
            };
            let comp_a = ComponentSlots {
                resource: "kv".into(),
                component: "k".into(),
                pool: "gpu-0".into(),
                rank: RankComponent { rank: 0, component: 0 },
                replica_key: ReplicaKey { layout: "canonical".into(), location: loc_a.clone() },
                layout_spec: spec.clone(),
                page_bytes: 16,
                aligned_group: None,
                token_shard: crate::service::models::ComponentTokenShard::Full,
                page_stripe: crate::service::models::PageStripe::FULL,
                allocations: Vec::new(),
            };
            let (rec_a, _) = reg.insert_or_get(
                Arc::new(PeerSessionRecord::new(key_a.clone(), 1, 16, vec![comp_a], Duration::from_secs(30), None, vec![])),
                None,
            );
            let key_b = PeerSessionKey {
                session_id: "sess-b".into(),
                parameter: "kv".into(),
                revision: "r1".into(),
                domain_key: "d1".into(),
            };
            let comp_b = ComponentSlots {
                resource: "kv".into(),
                component: "k".into(),
                pool: "gpu-1".into(),
                rank: RankComponent { rank: 1, component: 0 },
                replica_key: ReplicaKey { layout: "canonical".into(), location: loc_b.clone() },
                layout_spec: spec,
                page_bytes: 16,
                aligned_group: None,
                token_shard: crate::service::models::ComponentTokenShard::Full,
                page_stripe: crate::service::models::PageStripe::FULL,
                allocations: Vec::new(),
            };
            let _ = reg.insert_or_get(
                Arc::new(PeerSessionRecord::new(key_b, 2, 16, vec![comp_b], Duration::from_secs(30), None, vec![])),
                None,
            );
            assert_eq!(reg.sessions_using_locations(&[loc_a]), vec![key_a]);

            let _guard = rec_a.begin_outgoing_io().unwrap();
            let started = Instant::now();
            let err = rec_a.wait_io_drained_timeout(Duration::from_millis(60)).await.unwrap_err();
            assert!(matches!(err, DataFlowError::Busy(_)));
            assert!(started.elapsed() < Duration::from_secs(2));
        });
    }

    #[test]
    fn explicit_subscriber_routing_isolates_non_pd_and_terminal_decode_from_handoff_locks() {
        let reg = PeerSessionRegistry::new();
        assert!(!reg.has_explicit_subscriber_routing());

        let owner_nonpd = OwnerToken { epoch: 1, id: 1 };
        reg.register_subscribers_for_request(
            owner_nonpd,
            10,
            "sess-nonpd",
            "__routing__",
            "0",
            "127.0.0.1:9000",
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
        assert!(reg.has_explicit_subscriber_routing());
        assert!(reg.foreground_handoff_roles("sess-nonpd", "m:kv", "v1").is_empty());

        let owner_prefill = OwnerToken { epoch: 1, id: 2 };
        let owner_decode = OwnerToken { epoch: 1, id: 3 };
        let peer_decode = PeerParticipant {
            role: "llm".into(),
            endpoint: "127.0.0.1:9000".into(),
            domain_key: String::new(),
            peer_epoch: 0,
            parameter: Some("m:kv".into()),
            revision: Some("v1".into()),
        };
        let peer_prefill = PeerParticipant {
            role: "llm_prefill".into(),
            endpoint: "127.0.0.1:9000".into(),
            domain_key: String::new(),
            peer_epoch: 0,
            parameter: Some("m:kv".into()),
            revision: Some("v1".into()),
        };
        reg.register_subscribers_for_request(
            owner_prefill,
            20,
            "sess-pd",
            "m:kv",
            "v1",
            "127.0.0.1:9000",
            vec![peer_decode],
            vec!["llm".into()],
        )
        .unwrap();
        assert_eq!(reg.foreground_handoff_roles("sess-pd", "m:kv", "v1"), vec!["llm".to_string()]);
        assert_eq!(
            reg.foreground_handoff_roles_for_request(
                owner_prefill, 20, "sess-pd", "m:sequence_checkpoint", "v1"
            ),
            vec!["llm".to_string()]
        );

        reg.register_subscribers_for_request(
            owner_decode,
            21,
            "sess-pd",
            "m:kv",
            "v1",
            "127.0.0.1:9000",
            vec![peer_prefill],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(reg.foreground_handoff_roles("sess-pd", "m:kv", "v1"), vec!["llm".to_string()]);
        assert!(
            reg.foreground_handoff_roles_for_request(
                owner_decode, 21, "sess-pd", "m:sequence_checkpoint", "v1"
            )
            .is_empty()
        );

        reg.release_request_handoffs(owner_prefill, 20);
        assert!(reg.foreground_handoff_roles("sess-pd", "m:kv", "v1").is_empty());
        assert!(
            reg.foreground_handoff_roles_for_request(
                owner_prefill, 20, "sess-pd", "m:sequence_checkpoint", "v1"
            )
            .is_empty()
        );
    }
}
