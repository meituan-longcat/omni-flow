//! Remote receive targets use the same canonical replica entries and arena.
use super::*;
use std::collections::HashSet;
use std::time::{Duration, Instant};

pub(crate) fn staged_stream_ttl() -> Duration {
    crate::global_param::limits::STAGED_STREAM_IDLE_TTL
}
// The canonical page owns identity; its entry and this IO owner share one
// immutable allocation descriptor. Neither snapshot is a second slot authority.
struct IncomingItem {key:Arc<ReplicaKey>,handle:PageHandle,allocation:Option<Arc<Allocation>>,ord:usize}
pub(crate) struct IncomingReplicas {
    store:Arc<ReplicaStore>,items:Vec<IncomingItem>,leases:Vec<Arc<ReplicaLease>>,
    source_leases:Vec<SourceLease>,safe:bool,committed:bool,publication_started:bool}

/// Pre-publish physical source handle for forward layer-wise staged preload.
/// Holds an `AllocationRetention` pinning the exact write slot so it cannot be
/// freed/reused during DMA or RDMA export, without polluting `PageDirectory`
/// or marking the slot globally `Ready` before terminal publication.
pub(crate) struct StagedSourceLease {
    allocation: Arc<Allocation>,
    transport: Arc<dyn Transport>,
    _retention: Arc<crate::memory::AllocationRetention>}

impl StagedSourceLease {
    pub(crate) fn allocation(&self) -> &Allocation {
        &self.allocation
    }
    pub(crate) fn validate_read(&self) -> Result<()> {
        let _ = self.allocation.slot_key()?;
        Ok(())
    }
}

/// Unified read lease accepted by `RemoteSourceWork`, `RemoteMaterializer`,
/// `StagingBuffers`, and `IncomingReplicas`. Keeps `ReplicaLease` invariants
/// untouched while supporting pre-publish layer-wise staged source exports.
#[derive(Clone)]
pub(crate) enum SourceLease {
    Replica(Arc<ReplicaLease>),
    Staged(Arc<StagedSourceLease>)}

impl SourceLease {
    pub(crate) fn allocation(&self) -> &Allocation {
        match self {
            Self::Replica(lease) => lease.allocation(),
            Self::Staged(lease) => lease.allocation()}
    }
    pub(crate) fn validate_read(&self) -> Result<()> {
        match self {
            Self::Replica(lease) => lease.validate_read(),
            Self::Staged(lease) => lease.validate_read()}
    }
    pub(crate) fn transport(&self) -> &Arc<dyn Transport> {
        match self {
            Self::Replica(lease) => lease.transport_ref(),
            Self::Staged(lease) => &lease.transport}
    }
    pub(crate) fn prepare_remote_source(leases: &[Self]) -> Result<crate::memory::RemoteSource> {
        Self::prepare_remote_source_bounded(leases, None)
    }
    pub(crate) fn prepare_remote_source_bounded(leases: &[Self], byte_limits: Option<&[usize]>) -> Result<crate::memory::RemoteSource> {
        let ranges: Option<Vec<(usize, usize)>> = byte_limits.map(|limits| limits.iter().map(|&b| (0, b)).collect());
        Self::prepare_remote_source_ranges(leases, ranges.as_deref())
    }
    pub(crate) fn prepare_remote_source_ranges(leases: &[Self], byte_ranges: Option<&[(usize, usize)]>) -> Result<crate::memory::RemoteSource> {
        let first = leases.first().ok_or_else(|| DataFlowError::Invalid("empty remote source batch".into()))?;
        if leases.iter().any(|lease| !Arc::ptr_eq(first.transport(), lease.transport())) {
            return Err(DataFlowError::Invalid("remote source transport mismatch".into()));
        }
        for lease in leases {
            lease.validate_read()?;
        }
        let allocations: Vec<Allocation> = leases.iter().map(|lease| lease.allocation().clone()).collect();
        let prepared = match byte_ranges {
            Some(ranges) if ranges.iter().zip(&allocations).any(|(&(off, bytes), a)| off != 0 || bytes < a.bytes) => {
                first.transport().prepare_remote_source_ranges(&allocations, ranges)?
            }
            _ => first.transport().prepare_remote_source(&allocations)?,
        };
        for lease in leases {
            lease.validate_read()?;
        }
        Ok(prepared)
    }
}

struct StagedSourceEntry {
    owner: crate::lifecycle::OwnerToken,
    request: u64,
    allocation: Arc<Allocation>,
    descriptor: crate::global_param::metadata::redis::PublishedReplica,
    retention: Arc<crate::memory::AllocationRetention>,
    last_updated: Instant}

#[derive(Default)]
pub(super) struct StagedSourceRegistry {
    /// Keyed by `(PageIdentity, ReplicaKey)` with a small list of active
    /// concurrent request entries so overlapping requests never clobber one
    /// another's exact `(slot, generation)` staged export descriptor.
    entries: HashMap<(PageIdentity, ReplicaKey), Vec<StagedSourceEntry>, ahash::RandomState>}

/// Shared whole-slot reservation used by forward layer-wise staged preload.
/// All aligned layers of each logical page are allocated ONCE in `incoming`
/// (single `allocate_aligned_group` slot per logical page). Subsequent stages
/// write subsets of `(PageIdentity, ReplicaKey)` into their pre-allocated
/// destinations without re-allocating slots, and record completion in `written`.
/// If a full post-publish fallback arrives after partial stages, already-written
/// layers are skipped and only remaining layers are transferred into the same
/// reservation before one atomic `publish_all()`.
pub(crate) struct StagedIncomingReservation {
    incoming: Option<IncomingReplicas>,
    written_bits: Vec<u64>,
    written_count: usize,
    index: HashMap<(PageIdentity, ReplicaKey), usize, ahash::RandomState>,
    hint_sources: HashMap<PageIdentity, Vec<crate::global_param::metadata::redis::PublishedReplica>, ahash::RandomState>,
    page_valid_tokens: HashMap<u64, (usize, usize), ahash::RandomState>,
    in_flight_waves: usize,
    takeover_requested: bool}

struct StagedReservationRecord {
    id: u64,
    last_updated: Instant,
    logical_pages: HashSet<LogicalPageKey>,
    reservation: Arc<Mutex<StagedIncomingReservation>>}

#[derive(Default)]
pub(super) struct StagedReservationRegistry {
    next_id: u64,
    entries: Vec<StagedReservationRecord>,
    inflight_allocations: HashMap<Vec<LogicalPageKey>, Arc<tokio::sync::watch::Sender<bool>>, ahash::RandomState>}

/// Single-flight coordinator outcome for cross-IP PP whole-slot staged
/// reservation allocation. Ensures concurrent PP stage streams arriving for
/// the exact same logical pages allocate ONCE and share the resulting slot
/// reservation without TOCTOU `Busy` races.
pub(crate) enum StagedReservationSlot {
    Existing(u64, Arc<Mutex<StagedIncomingReservation>>),
    Leader(StagedReservationLeaderGuard),
}

pub(crate) struct StagedReservationLeaderGuard {
    store: Arc<ReplicaStore>,
    key: Vec<LogicalPageKey>,
    tx: Arc<tokio::sync::watch::Sender<bool>>,
}

impl Drop for StagedReservationLeaderGuard {
    fn drop(&mut self) {
        {
            let mut reg = self.store.staged_reservations.lock();
            if reg
                .inflight_allocations
                .get(&self.key)
                .is_some_and(|existing| Arc::ptr_eq(existing, &self.tx))
            {
                reg.inflight_allocations.remove(&self.key);
            }
        }
        let _ = self.tx.send(true);
    }
}

impl StagedIncomingReservation {
    #[inline]
    fn bit_words(len: usize) -> usize {
        len.div_ceil(64)
    }
    #[inline]
    fn bit_is_set_in(bits: &[u64], idx: usize) -> bool {
        let word = idx / 64;
        let bit = 1u64 << (idx % 64);
        bits.get(word).is_some_and(|w| (w & bit) != 0)
    }
    #[inline]
    fn bit_set_in(bits: &mut Vec<u64>, count: &mut usize, idx: usize) {
        let word = idx / 64;
        if word >= bits.len() {
            bits.resize(word + 1, 0);
        }
        let bit = 1u64 << (idx % 64);
        if (bits[word] & bit) == 0 {
            bits[word] |= bit;
            *count += 1;
        }
    }
    #[inline]
    fn bit_is_set(&self, idx: usize) -> bool {
        Self::bit_is_set_in(&self.written_bits, idx)
    }
    #[inline]
    fn bit_set(&mut self, idx: usize) {
        Self::bit_set_in(&mut self.written_bits, &mut self.written_count, idx);
    }
    pub(crate) fn new(incoming: IncomingReplicas) -> Self {
        let mut index = HashMap::with_capacity_and_hasher(incoming.items.len(), ahash::RandomState::default());
        for (idx, item) in incoming.items.iter().enumerate() {
            index.insert((item.handle.identity.clone(), item.key.as_ref().clone()), idx);
        }
        let words = Self::bit_words(incoming.items.len());
        Self {
            incoming: Some(incoming),
            written_bits: vec![0u64; words],
            written_count: 0,
            index,
            hint_sources: HashMap::with_hasher(ahash::RandomState::default()),
            page_valid_tokens: HashMap::with_hasher(ahash::RandomState::default()),
            in_flight_waves: 0,
            takeover_requested: false}
    }
    pub(crate) fn merge_page_valid_tokens(&mut self, bounds: &[(u64, u32, u32)]) {
        for &(pid, valid_tokens, page_size) in bounds {
            if page_size > 0 && valid_tokens > 0 && valid_tokens < page_size {
                self.page_valid_tokens.insert(pid, (page_size as usize, valid_tokens as usize));
            }
        }
    }
    pub(crate) fn valid_tokens_for_page(&self, page_id: u64) -> Option<(usize, usize)> {
        self.page_valid_tokens.get(&page_id).copied()
    }
    pub(crate) fn merge_hint_sources(
        &mut self,
        sources: &std::collections::BTreeMap<PageIdentity, Vec<crate::global_param::metadata::redis::PublishedReplica>>,
    ) {
        for (page, rows) in sources {
            let entry = self.hint_sources.entry(page.clone()).or_default();
            for row in rows {
                if !entry.contains(row) {
                    entry.push(row.clone());
                }
            }
        }
    }
    pub(crate) fn merged_hints_for(&self, page: &PageIdentity) -> Vec<crate::global_param::metadata::redis::PublishedReplica> {
        self.hint_sources.get(page).cloned().unwrap_or_default()
    }
    pub(crate) fn contains_target(&self, page: &PageIdentity, key: &ReplicaKey) -> bool {
        self.index.contains_key(&(page.clone(), key.clone()))
    }
    pub(crate) fn is_written(&self, page: &PageIdentity, key: &ReplicaKey) -> bool {
        self.index
            .get(&(page.clone(), key.clone()))
            .is_some_and(|&idx| self.bit_is_set(idx))
    }
    pub(crate) fn is_safe(&self) -> bool {
        self.incoming.as_ref().is_some_and(|inc| inc.safe && !inc.committed)
    }
    pub(crate) fn in_flight_waves(&self) -> usize {
        self.in_flight_waves
    }
    pub(crate) fn takeover_requested(&self) -> bool {
        self.takeover_requested
    }
    pub(crate) fn request_takeover(&mut self) {
        self.takeover_requested = true;
    }
    pub(crate) fn clear_takeover(&mut self) {
        self.takeover_requested = false;
    }
    /// Exact set of logical pages currently owned by `self.incoming`.
    pub(crate) fn logical_pages(&self) -> HashSet<LogicalPageKey> {
        let Some(incoming) = self.incoming.as_ref() else {
            return HashSet::new();
        };
        incoming
            .items
            .iter()
            .map(|item| item.handle.identity.logical_key())
            .collect()
    }
    pub(crate) fn begin_wave(&mut self) -> Result<()> {
        if self.incoming.is_none() || self.takeover_requested {
            return Err(DataFlowError::Stale("staged incoming reservation taken over or published".into()));
        }
        self.in_flight_waves = self.in_flight_waves.saturating_add(1);
        Ok(())
    }
    pub(crate) fn end_wave(&mut self) {
        self.in_flight_waves = self.in_flight_waves.saturating_sub(1);
        if self.in_flight_waves == 0 {
            if let Some(inc) = self.incoming.as_ref() {
                // Wake any foreground Decode waiter blocked on this reservation's
                // in-flight stage wave so it can adopt immediately without polling.
                for item in &inc.items {
                    item.handle.bump_revision();
                }
                if let Some(events) = inc.store.capacity_events() {
                    events.notify();
                }
            }
        }
    }
    pub(crate) fn covers_all_rows(&self, rows: &[(PageIdentity, ReplicaKey, usize)]) -> bool {
        let Some(incoming) = self.incoming.as_ref() else {
            return false;
        };
        if incoming.items.len() != rows.len() {
            return false;
        }
        rows.iter().all(|(page, key, bytes)| {
            self.index
                .get(&(page.clone(), key.clone()))
                .and_then(|&idx| incoming.items[idx].allocation.as_deref())
                .is_some_and(|alloc| alloc.bytes == *bytes)
        })
    }
    /// True when every item inside this reservation is contained in `rows` with
    /// matching byte size (allows Decode requesting extra trailing pages such as
    /// a newly completed seam page to adopt the staged prefix reservation cleanly).
    pub(crate) fn is_subset_of_rows(&self, rows: &[(PageIdentity, ReplicaKey, usize)]) -> bool {
        let Some(incoming) = self.incoming.as_ref() else {
            return false;
        };
        if incoming.items.is_empty() || incoming.items.len() > rows.len() {
            return false;
        }
        let row_map: HashMap<(&PageIdentity, &ReplicaKey), usize, ahash::RandomState> = rows
            .iter()
            .map(|(p, k, b)| ((p, k), *b))
            .collect();
        incoming.items.iter().all(|item| {
            item.allocation.as_deref().is_some_and(|alloc| {
                row_map
                    .get(&(&item.handle.identity, item.key.as_ref()))
                    .is_some_and(|&bytes| bytes == alloc.bytes)
            })
        })
    }
    pub(crate) fn unwritten_targets(&self) -> Vec<(PageIdentity, ReplicaKey, Allocation)> {
        let Some(incoming) = self.incoming.as_ref() else {
            return Vec::new();
        };
        incoming
            .items
            .iter()
            .enumerate()
            .filter_map(|(idx, item)| {
                if self.bit_is_set(idx) {
                    return None;
                }
                let alloc = item.allocation.as_deref()?.clone();
                Some((item.handle.identity.clone(), item.key.as_ref().clone(), alloc))
            })
            .collect()
    }
    pub(crate) fn target_allocation(&self, page: &PageIdentity, key: &ReplicaKey) -> Option<&Allocation> {
        let incoming = self.incoming.as_ref()?;
        let &idx = self.index.get(&(page.clone(), key.clone()))?;
        incoming.items[idx].allocation.as_deref()
    }
    pub(crate) fn all_written(&self) -> bool {
        self.incoming.as_ref().is_some_and(|inc| self.written_count >= inc.items.len())
    }
    pub(crate) fn written_count(&self) -> usize {
        self.written_count
    }
    pub(crate) fn retain_sources(&mut self, sources: impl IntoIterator<Item = SourceLease>) {
        if let Some(incoming) = self.incoming.as_mut() {
            incoming.retain_source_leases(sources);
        }
    }
    /// Clear `source_leases` retained for previously fenced staged waves once
    /// no IO is in flight. Safe because every prior wave's DMA/RDMA completed
    /// its physical fence before `end_wave()`.
    pub(crate) fn clear_fenced_source_leases(&mut self) {
        if self.in_flight_waves == 0 {
            if let Some(incoming) = self.incoming.as_mut() {
                if incoming.safe {
                    incoming.source_leases.clear();
                }
            }
        }
    }
    pub(crate) fn arm(&mut self) -> Result<()> {
        let incoming = self.incoming.as_mut().ok_or_else(|| DataFlowError::Stale("staged incoming reservation already published".into()))?;
        incoming.arm();
        Ok(())
    }
    pub(crate) fn fenced(&mut self) {
        if let Some(incoming) = self.incoming.as_mut() {
            incoming.fenced();
        }
    }
    pub(crate) fn mark_written(&mut self, keys: impl IntoIterator<Item = (PageIdentity, ReplicaKey)>) {
        for key in keys {
            if let Some(&idx) = self.index.get(&key) {
                self.bit_set(idx);
            }
        }
    }
    pub(crate) fn take_incoming(&mut self) -> Option<IncomingReplicas> {
        self.incoming.take()
    }
    pub(crate) fn overlaps_rows(&self, rows: &[(PageIdentity, ReplicaKey, usize)]) -> bool {
        if self.incoming.is_none() {
            return false;
        }
        rows.iter().any(|(p, k, _)| self.index.contains_key(&(p.clone(), k.clone())))
    }
    pub(crate) fn touches_locations(&self, locations: &HashSet<Location>) -> bool {
        let Some(incoming) = self.incoming.as_ref() else {
            return false;
        };
        incoming.items.iter().any(|item| locations.contains(&item.key.location))
    }
    pub(crate) fn max_slots_in_locations(&self, locations: &HashSet<Location>) -> usize {
        let Some(incoming) = self.incoming.as_ref() else {
            return 0;
        };
        let mut counts: HashMap<&Location, usize, ahash::RandomState> = HashMap::default();
        for item in &incoming.items {
            if locations.contains(&item.key.location) {
                *counts.entry(&item.key.location).or_default() += 1;
            }
        }
        counts.into_values().max().unwrap_or(0)
    }
    /// Extract the subset of `IncomingItem`s matching `rows` (e.g. GPU 0's
    /// aligned DP replica out of a multi-DP Decode MM staged reservation) into
    /// an independent `StagedIncomingReservation`, leaving non-matching items
    /// untouched for sibling replicas. Returns `None` if no items match or if
    /// extraction would split an aligned slot group.
    pub(crate) fn extract_matching_subset(
        &mut self,
        rows: &[(PageIdentity, ReplicaKey, usize)],
    ) -> Option<(StagedIncomingReservation, bool)> {
        if !self.is_safe() || self.in_flight_waves > 0 {
            return None;
        }
        let incoming = self.incoming.as_mut()?;
        let row_map: HashMap<(&PageIdentity, &ReplicaKey), usize, ahash::RandomState> = rows
            .iter()
            .map(|(p, k, b)| ((p, k), *b))
            .collect();
        let mut matched_flags = Vec::with_capacity(incoming.items.len());
        let mut matched_count = 0usize;
        for item in &incoming.items {
            let is_match = item.allocation.as_deref().is_some_and(|alloc| {
                row_map
                    .get(&(&item.handle.identity, item.key.as_ref()))
                    .is_some_and(|&bytes| bytes == alloc.bytes)
            });
            if is_match {
                matched_count += 1;
            }
            matched_flags.push(is_match);
        }
        if matched_count == 0 {
            return None;
        }
        if matched_count == incoming.items.len() {
            let taken_incoming = self.incoming.take()?;
            let mut extracted = StagedIncomingReservation::new(taken_incoming);
            extracted.written_bits = std::mem::take(&mut self.written_bits);
            extracted.written_count = std::mem::take(&mut self.written_count);
            extracted.page_valid_tokens = std::mem::take(&mut self.page_valid_tokens);
            self.index.clear();
            return Some((extracted, true));
        }
        // Ensure extraction never splits any aligned slot group for the same
        // logical page across the matched and remaining halves.
        let mut matched_locs_by_logical: HashMap<LogicalPageKey, HashSet<Location>, ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::default());
        let mut unmatched_locs_by_logical: HashMap<LogicalPageKey, HashSet<Location>, ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::default());
        for (item, &is_match) in incoming.items.iter().zip(&matched_flags) {
            let lkey = item.handle.identity.logical_key();
            if is_match {
                matched_locs_by_logical.entry(lkey).or_default().insert(item.key.location.clone());
            } else {
                unmatched_locs_by_logical.entry(lkey).or_default().insert(item.key.location.clone());
            }
        }
        for (lkey, matched_locs) in &matched_locs_by_logical {
            if let Some(unmatched_locs) = unmatched_locs_by_logical.get(lkey) {
                for loc in matched_locs {
                    let members = incoming.store.transport.aligned_group_locations(loc).unwrap_or_default();
                    if members.iter().any(|m| unmatched_locs.contains(m)) {
                        return None;
                    }
                }
            }
        }
        let mut matched_items = Vec::with_capacity(matched_count);
        let mut remaining_items = Vec::with_capacity(incoming.items.len() - matched_count);
        let mut matched_written_indices = Vec::new();
        let mut remaining_written_indices = Vec::new();
        for (old_idx, (item, is_match)) in incoming.items.drain(..).zip(matched_flags).enumerate() {
            let was_written = Self::bit_is_set_in(&self.written_bits, old_idx);
            if is_match {
                if was_written {
                    matched_written_indices.push(matched_items.len());
                }
                matched_items.push(item);
            } else {
                if was_written {
                    remaining_written_indices.push(remaining_items.len());
                }
                remaining_items.push(item);
            }
        }
        incoming.items = remaining_items;
        self.index.clear();
        for (idx, item) in incoming.items.iter().enumerate() {
            self.index.insert((item.handle.identity.clone(), item.key.as_ref().clone()), idx);
        }
        self.written_bits = vec![0u64; Self::bit_words(incoming.items.len())];
        self.written_count = 0;
        for new_idx in remaining_written_indices {
            Self::bit_set_in(&mut self.written_bits, &mut self.written_count, new_idx);
        }
        // All prior waves on `self` are fenced (`in_flight_waves == 0 && safe`),
        // so prior stage `source_leases` are no longer needed and must NOT be
        // cloned across independent DP slices (prevents cross-slice quarantine).
        incoming.source_leases.clear();
        let extracted_incoming = IncomingReplicas {
            store: incoming.store.clone(),
            items: matched_items,
            leases: Vec::new(),
            source_leases: Vec::new(),
            safe: true,
            committed: false,
            publication_started: false};
        let mut extracted = StagedIncomingReservation::new(extracted_incoming);
        extracted.page_valid_tokens = self.page_valid_tokens.clone();
        for new_idx in matched_written_indices {
            extracted.bit_set(new_idx);
        }
        Some((extracted, false))
    }
    /// Merge another disjoint safe reservation (e.g. a sibling chunk from a
    /// multi-chunk staged prefill stream) into `self` so foreground Decode can
    /// adopt and publish all completed chunks in a single materialization.
    pub(crate) fn merge_disjoint(&mut self, mut other: StagedIncomingReservation) -> bool {
        if !self.is_safe() || !other.is_safe() || self.in_flight_waves > 0 || other.in_flight_waves > 0 {
            return false;
        }
        let Some(other_inc) = other.incoming.as_ref() else {
            return false;
        };
        if other_inc.items.iter().any(|item| self.index.contains_key(&(item.handle.identity.clone(), item.key.as_ref().clone()))) {
            return false;
        }
        let Some(mut other_inc) = other.incoming.take() else {
            return false;
        };
        let Some(self_inc) = self.incoming.as_mut() else {
            other.incoming = Some(other_inc);
            return false;
        };
        other_inc.source_leases.clear();
        let base = self_inc.items.len();
        for (offset, item) in other_inc.items.drain(..).enumerate() {
            self.index.insert((item.handle.identity.clone(), item.key.as_ref().clone()), base + offset);
            self_inc.items.push(item);
            if other.bit_is_set(offset) {
                Self::bit_set_in(&mut self.written_bits, &mut self.written_count, base + offset);
            }
        }
        for (pid, bounds) in other.page_valid_tokens.drain() {
            self.page_valid_tokens.entry(pid).or_insert(bounds);
        }
        self.hint_sources.extend(other.hint_sources.drain());
        true
    }
}

impl ReplicaStore {
    fn insert_staged_reservation(
        &self,
        logical_pages: HashSet<LogicalPageKey>,
        reservation: Arc<Mutex<StagedIncomingReservation>>,
    ) -> u64 {
        let mut reg = self.staged_reservations.lock();
        if let Some(existing) = reg.entries.iter_mut().find(|entry| Arc::ptr_eq(&entry.reservation, &reservation)) {
            existing.last_updated = Instant::now();
            existing.logical_pages = logical_pages;
            return existing.id;
        }
        reg.next_id = reg.next_id.saturating_add(1).max(1);
        let id = reg.next_id;
        reg.entries.push(StagedReservationRecord {
            id,
            last_updated: Instant::now(),
            logical_pages,
            reservation});
        id
    }
    /// Register a whole-slot staged reservation and return a monotonically
    /// unique store-local `reservation_id` (never colliding across multiple
    /// Prefill instances/requests that reuse small `stream_id` integers).
    pub(crate) fn register_staged_reservation(
        &self,
        reservation: Arc<Mutex<StagedIncomingReservation>>,
    ) -> u64 {
        let logical_pages = reservation.lock().logical_pages();
        self.insert_staged_reservation(logical_pages, reservation)
    }
    /// Re-insert an adopted reservation back into the registry (e.g. when
    /// foreground Decode hits transient capacity pressure on `extra_rows`
    /// before any IO starts), preserving its exact logical-page footprint.
    pub(crate) fn restore_staged_reservation(
        &self,
        reservation: Arc<Mutex<StagedIncomingReservation>>,
    ) {
        let mut guard = reservation.lock();
        if !guard.is_safe() || guard.in_flight_waves() > 0 {
            return;
        }
        guard.clear_takeover();
        let logical_pages = guard.logical_pages();
        drop(guard);
        if logical_pages.is_empty() {
            return;
        }
        let _ = self.insert_staged_reservation(logical_pages, reservation);
    }
    /// Find a live staged reservation whose owned logical pages match
    /// `logical_pages` EXACTLY. Exact equality supports cross-IP PP stages
    /// sharing one aligned whole-slot reservation without ever confusing two
    /// concurrent requests that happen to share a common prefix.
    pub(crate) fn find_staged_reservation_for_pages(
        &self,
        logical_pages: &HashSet<LogicalPageKey>,
    ) -> Option<(u64, Arc<Mutex<StagedIncomingReservation>>)> {
        if logical_pages.is_empty() {
            return None;
        }
        let now = Instant::now();
        let mut reg = self.staged_reservations.lock();
        for entry in &mut reg.entries {
            if !entry.logical_pages.is_empty()
                && entry.logical_pages == *logical_pages
                && !entry.reservation.lock().takeover_requested()
            {
                entry.last_updated = now;
                return Some((entry.id, entry.reservation.clone()));
            }
        }
        None
    }
    /// Acquire single-flight ownership for allocating a whole-slot staged
    /// reservation covering `logical_pages`. If an equivalent live reservation
    /// already exists, returns `Existing`; if another PP stage stream is
    /// currently allocating it, subscribes under the lock (zero lost-wakeup
    /// window) and awaits completion before re-checking.
    pub(crate) async fn acquire_staged_reservation_slot(
        self: &Arc<Self>,
        logical_pages: &HashSet<LogicalPageKey>,
    ) -> StagedReservationSlot {
        let mut key: Vec<LogicalPageKey> = logical_pages.iter().cloned().collect();
        key.sort();
        loop {
            let mut rx = {
                let now = Instant::now();
                let mut reg = self.staged_reservations.lock();
                if !logical_pages.is_empty() {
                    for entry in &mut reg.entries {
                        if !entry.logical_pages.is_empty()
                            && entry.logical_pages == *logical_pages
                            && !entry.reservation.lock().takeover_requested()
                        {
                            entry.last_updated = now;
                            return StagedReservationSlot::Existing(entry.id, entry.reservation.clone());
                        }
                    }
                }
                if let Some(existing_tx) = reg.inflight_allocations.get(&key) {
                    existing_tx.subscribe()
                } else {
                    let (tx, _rx) = tokio::sync::watch::channel(false);
                    let tx = Arc::new(tx);
                    reg.inflight_allocations.insert(key.clone(), tx.clone());
                    return StagedReservationSlot::Leader(StagedReservationLeaderGuard {
                        store: self.clone(),
                        key,
                        tx,
                    });
                }
            };
            let _ = rx.wait_for(|&done| done).await;
        }
    }
    pub(crate) fn touch_staged_reservation(&self, reservation_id: u64) {
        let now = Instant::now();
        let mut reg = self.staged_reservations.lock();
        for entry in &mut reg.entries {
            if entry.id == reservation_id {
                entry.last_updated = now;
                break;
            }
        }
    }
    pub(crate) fn remove_staged_reservation(&self, reservation_id: u64) {
        let removed: Vec<_> = {
            let mut reg = self.staged_reservations.lock();
            let mut out = Vec::new();
            let mut idx = 0;
            while idx < reg.entries.len() {
                if reg.entries[idx].id == reservation_id {
                    out.push(reg.entries.swap_remove(idx));
                } else {
                    idx += 1;
                }
            }
            out
        };
        drop(removed);
    }
    /// Remove `reservation_id` if no sibling `PreloadWork` (e.g. another PP IP) or
    /// active wave still shares `reservation`. Drops uncommitted placeholders
    /// outside the registry lock so foreground Decode never blocks on a dead
    /// receiver's speculative reservation.
    pub(crate) fn remove_staged_reservation_if_unshared(
        &self,
        reservation_id: u64,
        reservation: &Arc<Mutex<StagedIncomingReservation>>,
    ) {
        let removed: Vec<_> = {
            let mut reg = self.staged_reservations.lock();
            let mut out = Vec::new();
            let mut idx = 0;
            while idx < reg.entries.len() {
                if reg.entries[idx].id == reservation_id
                    && Arc::ptr_eq(&reg.entries[idx].reservation, reservation)
                    && Arc::strong_count(reservation) <= 2
                    && reservation.lock().in_flight_waves() == 0
                {
                    out.push(reg.entries.swap_remove(idx));
                } else {
                    idx += 1;
                }
            }
            out
        };
        drop(removed);
    }
    /// Atomically remove `reservation_id` and extract its `IncomingReplicas`
    /// only when it is still owned by the staged registry (not yet adopted by
    /// foreground Decode or another receiver), safe, idle, and fully written.
    pub(crate) fn take_completed_staged_reservation(
        &self,
        reservation_id: u64,
        reservation: &Arc<Mutex<StagedIncomingReservation>>,
    ) -> Option<IncomingReplicas> {
        let mut taken = None;
        let removed = {
            let mut reg = self.staged_reservations.lock();
            let mut removed_entry = None;
            let mut idx = 0;
            while idx < reg.entries.len() {
                if reg.entries[idx].id == reservation_id
                    && Arc::ptr_eq(&reg.entries[idx].reservation, reservation)
                {
                    let mut guard = reservation.lock();
                    if guard.is_safe() && guard.in_flight_waves() == 0 && guard.all_written() {
                        taken = guard.take_incoming();
                        drop(guard);
                        removed_entry = Some(reg.entries.swap_remove(idx));
                    }
                    break;
                }
                idx += 1;
            }
            removed_entry
        };
        drop(removed);
        taken
    }
    pub(crate) fn adopt_staged_reservation_for_rows(
        &self,
        rows: &[(PageIdentity, ReplicaKey, usize)],
    ) -> Option<Arc<Mutex<StagedIncomingReservation>>> {
        if rows.is_empty() {
            return None;
        }
        // Reclaim any expired staged streams on demand so a dead upstream
        // sender can never leave orphaned `Writing` placeholders blocking Decode.
        let ttl = staged_stream_ttl();
        let now = Instant::now();
        let mut dropped = Vec::new();
        let mut adopted: Option<Arc<Mutex<StagedIncomingReservation>>> = None;
        {
            let mut reg = self.staged_reservations.lock();
            let mut detached_incoming = Vec::new();
            let mut idx = 0;
            while idx < reg.entries.len() {
                let expired = if now.saturating_duration_since(reg.entries[idx].last_updated) >= ttl {
                    let mut guard = reg.entries[idx].reservation.lock();
                    if guard.in_flight_waves() == 0 {
                        if let Some(inc) = guard.take_incoming() {
                            detached_incoming.push(inc);
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                if expired {
                    dropped.push(reg.entries.swap_remove(idx));
                } else {
                    idx += 1;
                }
            }
            // Fast path 1: adopt ALL disjoint subset reservations (e.g. multiple
            // chunked-prefill staged streams for the same prompt) ordered by
            // descending `written_count` so no already-transferred chunk is
            // discarded and re-fetched via `extra_rows`.
            let mut subset_candidates: Vec<(usize, usize)> = reg
                .entries
                .iter()
                .enumerate()
                .filter_map(|(i, entry)| {
                    let guard = entry.reservation.lock();
                    if guard.is_safe()
                        && guard.in_flight_waves() == 0
                        && (guard.covers_all_rows(rows) || guard.is_subset_of_rows(rows))
                    {
                        Some((i, guard.written_count()))
                    } else {
                        None
                    }
                })
                .collect();
            subset_candidates.sort_unstable_by(|a, b| b.1.cmp(&a.1));
            let mut claimed_targets: HashSet<(PageIdentity, ReplicaKey), ahash::RandomState> =
                HashSet::with_hasher(ahash::RandomState::default());
            let mut adopted_indices: Vec<usize> = Vec::new();
            let mut merged_res: Option<Arc<Mutex<StagedIncomingReservation>>> = None;
            for (cand_idx, _) in subset_candidates {
                let candidate = &reg.entries[cand_idx].reservation;
                let is_disjoint = {
                    let guard = candidate.lock();
                    guard.incoming.as_ref().is_some_and(|inc| {
                        inc.items
                            .iter()
                            .all(|item| !claimed_targets.contains(&(item.handle.identity.clone(), item.key.as_ref().clone())))
                    })
                };
                if !is_disjoint {
                    continue;
                }
                if let Some(base) = merged_res.as_ref() {
                    let extracted = {
                        let mut guard = candidate.lock();
                        guard.clear_fenced_source_leases();
                        guard.extract_matching_subset(rows)
                    };
                    if let Some((sub_res, true)) = extracted {
                        let mut base_guard = base.lock();
                        if base_guard.merge_disjoint(sub_res) {
                            for (p, k) in base_guard.index.keys() {
                                claimed_targets.insert((p.clone(), k.clone()));
                            }
                            adopted_indices.push(cand_idx);
                        }
                    }
                } else {
                    let mut guard = candidate.lock();
                    guard.clear_fenced_source_leases();
                    for (p, k) in guard.index.keys() {
                        claimed_targets.insert((p.clone(), k.clone()));
                    }
                    drop(guard);
                    merged_res = Some(candidate.clone());
                    adopted_indices.push(cand_idx);
                }
            }
            if !adopted_indices.is_empty() {
                adopted_indices.sort_unstable_by(|a, b| b.cmp(a));
                for pos in adopted_indices {
                    let entry = reg.entries.swap_remove(pos);
                    if merged_res.as_ref().is_none_or(|base| !Arc::ptr_eq(base, &entry.reservation)) {
                        dropped.push(entry);
                    }
                }
                adopted = merged_res;
            }
            // Fast path 2: extract disjoint matching slices from multi-group
            // reservations (e.g. a multi-rank Decode MM holding GPU 0 + GPU 1
            // across one or more chunked-prefill streams), merging all disjoint
            // slices into `adopted` while preserving sibling ranks' slices.
            let remaining_rows: Vec<(PageIdentity, ReplicaKey, usize)> = if claimed_targets.is_empty() {
                rows.to_vec()
            } else {
                rows.iter()
                    .filter(|(p, k, _)| !claimed_targets.contains(&(p.clone(), k.clone())))
                    .cloned()
                    .collect()
            };
            if !remaining_rows.is_empty() {
                let mut idx = 0;
                while idx < reg.entries.len() {
                    let slice_rows: Vec<(PageIdentity, ReplicaKey, usize)> = if claimed_targets.is_empty() {
                        rows.to_vec()
                    } else {
                        rows.iter()
                            .filter(|(p, k, _)| !claimed_targets.contains(&(p.clone(), k.clone())))
                            .cloned()
                            .collect()
                    };
                    if slice_rows.is_empty() {
                        break;
                    }
                    let (extracted, remaining_logical) = {
                        let mut guard = reg.entries[idx].reservation.lock();
                        if guard.is_safe() && guard.in_flight_waves() == 0 && guard.overlaps_rows(&slice_rows) {
                            let ex = guard.extract_matching_subset(&slice_rows);
                            let rem = ex.as_ref().map(|_| guard.logical_pages());
                            (ex, rem)
                        } else {
                            (None, None)
                        }
                    };
                    if let Some((sub_res, empty_after)) = extracted {
                        if empty_after {
                            dropped.push(reg.entries.swap_remove(idx));
                        } else {
                            if let Some(rem_pages) = remaining_logical {
                                reg.entries[idx].logical_pages = rem_pages;
                            }
                            idx += 1;
                        }
                        for (p, k) in sub_res.index.keys() {
                            claimed_targets.insert((p.clone(), k.clone()));
                        }
                        if let Some(base) = adopted.as_ref() {
                            let _ = base.lock().merge_disjoint(sub_res);
                        } else {
                            adopted = Some(Arc::new(Mutex::new(sub_res)));
                        }
                        continue;
                    }
                    idx += 1;
                }
            }
            // Signal takeover on any still-overlapping in-flight waves, and drop
            // any idle conflicting speculative reservations that could not be
            // adopted so foreground Decode never spins on `DeviceCapacity`.
            // Explicitly detach `IncomingReplicas` from idle conflicting
            // reservations even if a background `PreloadWork::staged_streams`
            // still holds a second `Arc` handle, so `Writing` placeholders are
            // released immediately before foreground `prepare_incoming`.
            let mut idx = 0;
            while idx < reg.entries.len() {
                if adopted.as_ref().is_some_and(|a| Arc::ptr_eq(a, &reg.entries[idx].reservation)) {
                    dropped.push(reg.entries.swap_remove(idx));
                    continue;
                }
                let (in_flight, overlaps) = {
                    let mut guard = reg.entries[idx].reservation.lock();
                    let overlaps = guard.overlaps_rows(rows);
                    let in_flight = guard.in_flight_waves();
                    if overlaps && in_flight > 0 {
                        guard.request_takeover();
                    } else if overlaps && in_flight == 0 {
                        if let Some(inc) = guard.take_incoming() {
                            detached_incoming.push(inc);
                        }
                    }
                    (in_flight, overlaps)
                };
                if overlaps && in_flight == 0 {
                    dropped.push(reg.entries.swap_remove(idx));
                } else {
                    idx += 1;
                }
            }
            drop(reg);
            drop(detached_incoming);
            drop(dropped);
            return adopted;
        }
    }
    pub(crate) fn has_live_staged_reservation(&self, reservation_id: u64) -> bool {
        self.staged_reservations.lock().entries.iter().any(|entry| entry.id == reservation_id)
    }
    /// Drop all idle staged reservations targeting `locations` during explicit
    /// pool retirement / role conversion. Rejects with `Busy` if any staged
    /// reservation on those locations still has an active wave in flight.
    pub(crate) fn clear_staged_reservations_for_locations(
        &self,
        locations: &[Location],
    ) -> Result<usize> {
        if locations.is_empty() {
            return Ok(0);
        }
        let target: HashSet<Location> = locations.iter().cloned().collect();
        let mut detached_incoming = Vec::new();
        let removed: Vec<StagedReservationRecord> = {
            let mut reg = self.staged_reservations.lock();
            for entry in &reg.entries {
                let guard = entry.reservation.lock();
                if guard.touches_locations(&target) && guard.in_flight_waves() > 0 {
                    return Err(DataFlowError::Busy(
                        "staged preload wave still in flight on retiring pool".into(),
                    ));
                }
            }
            let mut out = Vec::new();
            let mut idx = 0;
            while idx < reg.entries.len() {
                let matches = {
                    let mut guard = reg.entries[idx].reservation.lock();
                    if guard.touches_locations(&target) {
                        if let Some(inc) = guard.take_incoming() {
                            detached_incoming.push(inc);
                        }
                        true
                    } else {
                        false
                    }
                };
                if matches {
                    out.push(reg.entries.swap_remove(idx));
                } else {
                    idx += 1;
                }
            }
            out
        };
        let count = removed.len();
        drop(detached_incoming);
        drop(removed);
        Ok(count)
    }

    pub(crate) fn expire_staged_reservations(&self, ttl: std::time::Duration) -> usize {
        let now = Instant::now();
        let mut detached_incoming = Vec::new();
        let expired: Vec<_> = {
            let mut reg = self.staged_reservations.lock();
            let mut out = Vec::new();
            let mut idx = 0;
            while idx < reg.entries.len() {
                let is_expired = if now.saturating_duration_since(reg.entries[idx].last_updated) >= ttl {
                    let mut guard = reg.entries[idx].reservation.lock();
                    if guard.in_flight_waves() == 0 {
                        if let Some(inc) = guard.take_incoming() {
                            detached_incoming.push(inc);
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                if is_expired {
                    out.push(reg.entries.swap_remove(idx));
                } else {
                    idx += 1;
                }
            }
            out
        };
        let count = expired.len();
        drop(detached_incoming);
        drop(expired);
        count
    }
    /// Under foreground pool capacity pressure, reclaim idle speculative staged
    /// reservations occupying `locations` that do not overlap `protected`
    /// logical pages (and have no in-flight wave). Evicts least-written / oldest
    /// speculative reservations first so foreground allocations never starve
    /// behind unclaimed background preloads.
    pub(crate) fn reclaim_idle_staged_reservations_for_locations(
        &self,
        locations: &HashSet<Location>,
        protected: &HashSet<LogicalPageKey>,
        target_slots: usize,
    ) -> usize {
        if locations.is_empty() || target_slots == 0 {
            return 0;
        }
        let mut detached_incoming = Vec::new();
        let dropped: Vec<StagedReservationRecord> = {
            let mut reg = self.staged_reservations.lock();
            if reg.entries.is_empty() {
                return 0;
            }
            let mut candidates: Vec<(usize, usize, Instant, usize)> = reg
                .entries
                .iter()
                .enumerate()
                .filter_map(|(idx, entry)| {
                    if !protected.is_empty() && entry.logical_pages.iter().any(|p| protected.contains(p)) {
                        return None;
                    }
                    let guard = entry.reservation.lock();
                    if guard.in_flight_waves() > 0 || !guard.touches_locations(locations) {
                        return None;
                    }
                    let slots = guard.max_slots_in_locations(locations).max(1);
                    Some((idx, guard.written_count(), entry.last_updated, slots))
                })
                .collect();
            if candidates.is_empty() {
                return 0;
            }
            candidates.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.cmp(&b.2)));
            let mut chosen_indices = Vec::new();
            let mut freed_est = 0usize;
            for (idx, _, _, slots) in candidates {
                chosen_indices.push(idx);
                freed_est = freed_est.saturating_add(slots);
                if freed_est >= target_slots {
                    break;
                }
            }
            chosen_indices.sort_unstable_by(|a, b| b.cmp(a));
            chosen_indices
                .into_iter()
                .map(|idx| {
                    let entry = reg.entries.swap_remove(idx);
                    {
                        let mut guard = entry.reservation.lock();
                        if guard.in_flight_waves() == 0 {
                            if let Some(inc) = guard.take_incoming() {
                                detached_incoming.push(inc);
                            }
                        }
                    }
                    entry
                })
                .collect()
        };
        let count = dropped.len();
        drop(detached_incoming);
        drop(dropped);
        count
    }
    /// Register pre-publish staged sources for forward layer-wise preload.
    /// Keeps slots physically pinned via `AllocationRetention` (without
    /// entering `PageDirectory` or `Ready` visibility) until `clear_staged_sources`
    /// or sliding TTL expiry.
    pub(crate) fn register_staged_sources(
        &self,
        owner: crate::lifecycle::OwnerToken,
        request: u64,
        items: Vec<(PageIdentity, ReplicaKey, Allocation, crate::global_param::metadata::redis::PublishedReplica, crate::memory::AllocationRetention)>,
    ) {
        if items.is_empty() {
            return;
        }
        let now = Instant::now();
        let mut reg = self.staged_sources.lock();
        for (page, key, allocation, descriptor, retention) in items {
            let list = reg.entries.entry((page, key)).or_default();
            if let Some(existing) = list.iter_mut().find(|e| {
                e.owner == owner && e.request == request && e.descriptor == descriptor
            }) {
                existing.last_updated = now;
            } else {
                list.push(StagedSourceEntry {
                    owner,
                    request,
                    allocation: Arc::new(allocation),
                    descriptor,
                    retention: Arc::new(retention),
                    last_updated: now});
            }
        }
    }
    fn remove_staged_sources_where(
        &self,
        mut predicate: impl FnMut(&StagedSourceEntry) -> bool,
    ) -> usize {
        let mut dropped = Vec::new();
        {
            let mut reg = self.staged_sources.lock();
            reg.entries.retain(|_, list| {
                let mut idx = 0;
                while idx < list.len() {
                    if predicate(&list[idx]) {
                        dropped.push(list.swap_remove(idx));
                    } else {
                        idx += 1;
                    }
                }
                !list.is_empty()
            });
        }
        let count = dropped.len();
        drop(dropped);
        count
    }
    pub(crate) fn clear_staged_sources_for_request(
        &self,
        owner: crate::lifecycle::OwnerToken,
        request: u64,
    ) -> usize {
        self.remove_staged_sources_where(|entry| entry.owner == owner && entry.request == request)
    }
    pub(crate) fn clear_staged_sources_for_owner(&self, owner: crate::lifecycle::OwnerToken) -> usize {
        self.remove_staged_sources_where(|entry| entry.owner == owner)
    }
    pub(crate) fn clear_staged_sources_for_locations(&self, locations: &[Location]) -> usize {
        if locations.is_empty() {
            return 0;
        }
        let target: HashSet<&Location> = locations.iter().collect();
        self.remove_staged_sources_where(|entry| target.contains(&entry.allocation.location))
    }
    pub(crate) fn expire_staged_sources(&self, ttl: std::time::Duration) -> usize {
        let now = Instant::now();
        self.remove_staged_sources_where(|entry| now.saturating_duration_since(entry.last_updated) >= ttl)
    }
    pub(crate) fn acquire_staged_source(
        &self,
        identity: &PageIdentity,
        key: &ReplicaKey,
        expected: &crate::global_param::metadata::redis::PublishedReplica,
    ) -> Option<StagedSourceLease> {
        if expected.state != "ready" {
            return None;
        }
        let mut reg = self.staged_sources.lock();
        let list = reg.entries.get_mut(&(identity.clone(), key.clone()))?;
        let entry = list.iter_mut().find(|e| e.descriptor == *expected)?;
        entry.last_updated = Instant::now();
        Some(StagedSourceLease {
            allocation: entry.allocation.clone(),
            transport: self.transport.clone(),
            _retention: entry.retention.clone()})
    }
    pub(crate) fn staged_source_bytes(&self, identity: &PageIdentity, key: &ReplicaKey) -> Option<usize> {
        let reg = self.staged_sources.lock();
        reg.entries
            .get(&(identity.clone(), key.clone()))
            .and_then(|list| list.first())
            .map(|entry| entry.allocation.bytes)
    }
}
impl ReplicaStore {
    pub(crate) fn prepare_incoming(self:&Arc<Self>,rows:&[(PageIdentity,ReplicaKey,usize)])->Result<IncomingReplicas> {
        if rows.is_empty() || rows.len()>1_048_576 {return Err(DataFlowError::Invalid("incoming replica batch".into()));}
        // Geometry preflight precedes every canonical claim. All target pools
        // still enter one original arena group decision; IO waves never reserve
        // partial capacity and then wait for their remaining targets.
        let mut geometry:HashMap<&Location,(usize,usize,Option<usize>),ahash::RandomState>=HashMap::with_hasher(ahash::RandomState::new());let mut total_bytes=0usize;
        for (_,key,bytes) in rows {
            total_bytes=total_bytes.checked_add(*bytes).ok_or_else(||DataFlowError::Exhausted("incoming aggregate bytes".into()))?;
            let shape=geometry.entry(&key.location).or_insert((*bytes,0,None));shape.1+=1;
            if shape.0!=*bytes || shape.1>65536 {return Err(DataFlowError::Invalid("incoming per-pool geometry".into()));}
        }
        if geometry.len()>crate::types::MAX_MODEL_COMPONENTS {return Err(DataFlowError::Invalid("incoming pool group bound".into()));}
        let mut incoming=IncomingReplicas {store:self.clone(),items:Vec::new(),leases:Vec::new(),source_leases:Vec::new(),safe:true,committed:false,publication_started:false};
        let mut seen:HashSet<(&PageIdentity,&ReplicaKey),ahash::RandomState>=HashSet::with_capacity_and_hasher(rows.len(),ahash::RandomState::new());
        let mut validated_keys:HashSet<&ReplicaKey,ahash::RandomState>=HashSet::with_capacity_and_hasher(geometry.len(),ahash::RandomState::new());
        let mut first_seen_page:HashMap<(&str,&str,&str,u64),usize,ahash::RandomState>=HashMap::with_hasher(ahash::RandomState::new());
        let mut row_ords: Vec<usize> = Vec::with_capacity(rows.len());
        for (identity,key,bytes) in rows {
            if validated_keys.insert(key) {
                key.validate()?;
            }
            if *bytes==0 || !seen.insert((identity,key)) {return Err(DataFlowError::Invalid("incoming replica identity/size".into()));}
            let next_ord = first_seen_page.len();
            let ord = *first_seen_page
                .entry((identity.parameter.as_ref(), identity.revision.as_ref(), identity.schema.as_ref(), identity.page_id))
                .or_insert(next_ord);
            row_ords.push(ord);
        }
        let indexed_pools = self.index_pools_batch_keys(validated_keys.iter().copied(), validated_keys.len());
        let now = std::time::Instant::now();
        // Stop at the first occupied target without eagerly creating the rest
        // of a large request's directory. Each wave owns only original handles.
        let mut offset = 0usize;
        let mut chunk_size = 256usize;
        while offset < rows.len() {
            let end = (offset + chunk_size).min(rows.len());
            let chunk_rows = &rows[offset..end];
            let chunk_ords = &row_ords[offset..end];
            let handles=self.create_pages(chunk_rows.iter().map(|(identity,_,_)|identity))?;
            for (((_,key,bytes),&ord),handle) in chunk_rows.iter().zip(chunk_ords).zip(handles) {
                let mut page=handle.lock();
                if let Some(entry)=page.replicas.get(key) {
                    if entry.phase()==ReplicaPhase::Quarantined {return Err(DataFlowError::Transfer("incoming canonical target is quarantined".into()));}
                    if entry.phase()!=ReplicaPhase::Ready || entry.publication_owner.is_some() {
                        return Err(DataFlowError::DeviceCapacity(crate::memory::CapacityTicket::from_revision(handle.revision_arc())));
                    }
                    let lease=self.lease(&handle,&mut page,key)?;
                    if lease.allocation().bytes!=*bytes {return Err(DataFlowError::Invalid("incoming ready page size".into()));}
                    incoming.leases.push(Arc::new(lease));continue;
                }
                let (pool_idx, shared_key) = &indexed_pools[key];
                let membership = pool_idx.membership(shared_key.clone(), &handle);
                // Never call `should_publish_fine_replica_to_metadata_for_target`
                // while holding `page`'s mutex (it acquires other pages' locks out
                // of pointer order and can AB-BA deadlock with `claim_retirement_rows`).
                // `IncomingReplicas::publish` sets exact `metadata_published` on commit.
                page.replicas.insert(shared_key.clone(),Entry {_scan_membership:membership,publication_owner:None,touched:now,allocation:None,column_view:None,pending_failed:false,metadata_published:false,sessions:None,source:None});
                drop(page);incoming.items.push(IncomingItem {key:shared_key.clone(),handle,allocation:None,ord});
            }
            offset = end;
            chunk_size = (chunk_size * 4).min(2048);
        }
        if incoming.items.is_empty() {return Ok(incoming);}
        // Each component consumes an identical logical-page order before the
        // arena assigns shared slot indices; input wire order is not authority.
        incoming.items.sort_by(|a,b| {
            (&a.handle.identity.parameter,&a.handle.identity.revision,&a.handle.identity.schema,a.ord,a.handle.identity.page_id,&a.handle.identity.component)
                .cmp(&(&b.handle.identity.parameter,&b.handle.identity.revision,&b.handle.identity.schema,b.ord,b.handle.identity.page_id,&b.handle.identity.component))
        });
        let mut requests:Vec<(Location,usize,usize)>=Vec::new();
        // One position list per pool serves coverage validation and allocation
        // installation; the existing geometry index selects it in constant time.
        let mut groups:Vec<Vec<usize>>=Vec::new();
        for (position,item) in incoming.items.iter().enumerate() {
            let (bytes,_,index)=geometry.get_mut(&item.key.location).unwrap();
            let route=*index.get_or_insert_with(|| {
                requests.push((item.key.location.clone(),*bytes,0));groups.push(Vec::new());requests.len()-1
            });
            requests[route].2+=1;groups[route].push(position);
        }
        let mut aligned=false;let mut checked=vec![false;requests.len()];
        for (index,(location,_,_)) in requests.iter().enumerate() {
            if checked[index] {continue;}
            let members=self.transport.aligned_group_locations(location)?;
            aligned|=!members.is_empty();
            // Startup registration fixes each physical owner and its members.
            // Validate each owner's ordered logical coverage once, not once per rank.
            let signature=|position:usize| {
                let id=&incoming.items[position].handle.identity;
                (&id.parameter,&id.revision,&id.schema,id.page_id)
            };
            for member in &members {
                let Some(peer)=geometry.get(member).and_then(|shape|shape.2) else {
                    return Err(DataFlowError::Invalid("aligned incoming logical page coverage differs".into()));
                };
                if groups[index].len()!=groups[peer].len() || groups[index].iter().zip(&groups[peer])
                    .any(|(left,right)|signature(*left)!=signature(*right)) {
                    return Err(DataFlowError::Invalid("aligned incoming logical page coverage differs".into()));
                }
                checked[peer]=true;
            }
            checked[index]=true;
        }
        let allocated=if aligned {self.transport.allocate_aligned_group(&requests)?} else {self.transport.allocate_group(&requests)?};
        let mut slots:HashSet<_,ahash::RandomState>=HashSet::with_capacity_and_hasher(incoming.items.len(),ahash::RandomState::new());
        if allocated.len()!=requests.len() || allocated.iter().zip(&requests).any(|(items,(location,bytes,count))|
            items.len()!=*count || items.iter().any(|allocation|allocation.location!=*location || allocation.bytes!=*bytes
                || !allocation.slot_key().is_ok_and(|slot|slots.insert(slot)))) {
            // A malformed result cannot prove coverage of the original physical
            // reservation. Preserve every returned descriptor and its transport
            // in the existing unknown-owner queue, even for surplus groups.
            // Canonical placeholders remain quarantined; no free is attempted.
            incoming.safe=false;
            self.deferred_releases.retain_unknown(release::DeferredOwner::Staging {
                transport:self.transport.clone(),allocations:allocated.into_iter().flatten().collect()});
            return Err(DataFlowError::Quarantined("incoming allocation cardinality or geometry".into()));
        }
        for (positions,allocations) in groups.into_iter().zip(allocated) {
            for (position,allocation) in positions.into_iter().zip(allocations) {
                let item=&mut incoming.items[position];let allocation=Arc::new(allocation);let mut page=item.handle.lock();
                let entry=page.replicas.get_mut(item.key.as_ref()).unwrap();entry.allocation=Some(allocation.clone());entry.set_phase(ReplicaPhase::Writing);
                item.allocation=Some(allocation);
            }
        }
        Ok(incoming)
    }
}
impl IncomingReplicas {
    pub fn targets(&self)->impl ExactSizeIterator<Item=(&PageIdentity,&ReplicaKey,&Allocation)>+'_ {
        self.items.iter().map(|i|(&i.handle.identity,i.key.as_ref(),i.allocation.as_deref().unwrap()))
    }
    /// Mark all owned incoming canonical page handles changed directly and
    /// notify capacity waiters, avoiding a redundant PageDirectory lookup scan.
    pub(crate) fn mark_handles_changed(&self) {
        for item in &self.items {
            item.handle.lock().changed = true;
        }
        if let Some(events) = self.store.capacity_events() {
            events.notify();
        }
    }
    /// Transfer existing source leases before submitting physical IO. The same
    /// owner validates them before publication and retains them on unknown IO,
    /// including future cancellation and unwinding without a return value.
    pub(crate) fn retain_sources(&mut self,sources:impl IntoIterator<Item=Arc<ReplicaLease>>) {self.leases.extend(sources);}
    pub(crate) fn retain_source_leases(&mut self,sources:impl IntoIterator<Item=SourceLease>) {self.source_leases.extend(sources);}
    pub(super) fn arm_with_sources(&mut self,sources:impl IntoIterator<Item=Arc<ReplicaLease>>) {
        self.retain_sources(sources);self.arm();
    }
    pub(super) fn complete_io(&mut self,outcome:Completion)->Result<()> {
        match outcome {
            Completion::Complete=>{self.fenced();Ok(())},
            Completion::FailedSafe(reason)=>{self.fenced();Err(DataFlowError::Transfer(reason))},
            Completion::Unavailable(ticket)=>{self.fenced();Err(DataFlowError::DeviceCapacity(ticket))},
            Completion::Unknown(reason)=>Err(DataFlowError::Quarantined(reason))}
    }
    pub fn arm(&mut self) {self.safe=false;}
    pub fn fenced(&mut self) {self.safe=true;}
    pub async fn publish(&mut self)->Result<()> {
        for lease in &self.leases {lease.validate_read()?;}
        for lease in &self.source_leases {lease.validate_read()?;}
        if !self.safe {return Err(DataFlowError::Quarantined("incoming IO lacks completion fence".into()));}
        if self.committed {return Ok(());}
        let _wake=CanonicalWake {pages:self.items.iter().map(|i|i.handle.clone()).collect(),events:self.store.capacity_events()};
        let macro_enabled = self.store.macro_page_policy().enabled();
        let mut published_mask = vec![false; self.items.len()];
        if let Some(metadata)=&self.store.metadata {
            // Split-field borrows allow zero-clone `PublicationRefView` across the metadata await.
            let items = &self.items;
            let store = &self.store;
            let publication_started = &mut self.publication_started;
            let safe = &mut self.safe;
            let mut batch_pages_by_target: HashMap<&ReplicaKey, std::collections::HashSet<u64>, ahash::RandomState> =
                HashMap::with_hasher(ahash::RandomState::new());
            if macro_enabled {
                for item in items {
                    batch_pages_by_target
                        .entry(item.key.as_ref())
                        .or_default()
                        .insert(item.handle.identity.page_id);
                }
            }
            // Every target belongs to this one original receive operation.
            // Batch components of the same resource while caching immutable policy lookups.
            let mut views: Vec<crate::global_param::metadata::PublicationRefView<'_>> = Vec::with_capacity((items.len() + 255) / 256);
            if !macro_enabled {
                for (idx, item) in items.iter().enumerate() {
                    let page = &item.handle.identity;
                    let key = item.key.as_ref();
                    let allocation = item.allocation.as_deref().unwrap();
                    published_mask[idx] = true;
                    let append = views.last().is_some_and(|view| {
                        let first = view.pages[0].0;
                        view.pages.len() < 256
                            && (&first.parameter, &first.revision, &first.schema) == (&page.parameter, &page.revision, &page.schema)
                    });
                    if append {
                        views.last_mut().unwrap().pages.push((page, key, allocation));
                    } else {
                        let mut pages = Vec::with_capacity(items.len().saturating_sub(idx).min(256));
                        pages.push((page, key, allocation));
                        views.push(crate::global_param::metadata::PublicationRefView { pages });
                    }
                }
            } else {
                let mut candidates: Vec<(usize, &PageIdentity, &ReplicaKey, &Allocation, Option<(LogicalPageKey, Location, usize)>)> =
                    Vec::with_capacity(items.len());
                let mut aligned_group_cache: HashMap<&Location, Option<(Location, usize)>, ahash::RandomState> =
                    HashMap::with_hasher(ahash::RandomState::new());
                let mut aligned_group_counts: HashMap<(LogicalPageKey, Location), (usize, std::collections::HashSet<&Location, ahash::RandomState>), ahash::RandomState> =
                    HashMap::with_hasher(ahash::RandomState::new());
                for (idx, item) in items.iter().enumerate() {
                    let page = &item.handle.identity;
                    let key = item.key.as_ref();
                    let allocation = item.allocation.as_deref().unwrap();
                    let batch_set = batch_pages_by_target.get(key);
                    if !store.should_publish_fine_replica_to_metadata_for_target(page, key, batch_set) {
                        continue;
                    }
                    let aligned_tag = if store.effective_macro_pages_for(page) > 1
                        && store.has_complete_local_stripes_for(key)
                    {
                        let info = aligned_group_cache
                            .entry(&key.location)
                            .or_insert_with(|| {
                                let members = store
                                    .transport
                                    .aligned_group_locations(&key.location)
                                    .unwrap_or_default();
                                if members.len() > 1 {
                                    members.iter().min().cloned().map(|anchor| (anchor, members.len()))
                                } else {
                                    None
                                }
                            })
                            .clone();
                        if let Some((anchor, expected_len)) = info {
                            let gkey = (page.logical_key(), anchor.clone());
                            aligned_group_counts
                                .entry(gkey.clone())
                                .or_insert_with(|| (expected_len, std::collections::HashSet::with_hasher(ahash::RandomState::new())))
                                .1
                                .insert(&key.location);
                            Some((gkey.0, anchor, expected_len))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    candidates.push((idx, page, key, allocation, aligned_tag));
                }
                for (idx, page, key, allocation, aligned_tag) in candidates {
                    if let Some((logical_key, anchor, expected_len)) = aligned_tag {
                        let seen_len = aligned_group_counts
                            .get(&(logical_key, anchor))
                            .map_or(0, |(_, locs)| locs.len());
                        if seen_len != expected_len {
                            // Never publish a partial component subset of an aligned pool group
                            // into legacy `:page:` keys; `try_mirror_mount_and_publish_for_pages`
                            // publishes the full aligned group atomically once all members are Ready.
                            continue;
                        }
                    }
                    published_mask[idx] = true;
                    let append = views.last().is_some_and(|view| {
                        let first = view.pages[0].0;
                        view.pages.len() < 256
                            && (&first.parameter, &first.revision, &first.schema) == (&page.parameter, &page.revision, &page.schema)
                    });
                    if append {
                        views.last_mut().unwrap().pages.push((page, key, allocation));
                    } else {
                        views.push(crate::global_param::metadata::PublicationRefView { pages: vec![(page, key, allocation)] });
                    }
                }
            }
            if !views.is_empty() {
                *publication_started=true; // actual receive IO was fenced above
                *safe=false; // publication ACK can be lost after commit
                let mut published_batches:Vec<usize>=Vec::new();
                for (wave_index, wave) in views.chunks(256).enumerate() {
                    let wave_base=wave_index*256;
                    let oom_error:Option<DataFlowError>=match metadata.publish_ref_views(wave).await {
                        Ok(outcomes) if outcomes.len()==wave.len() => {
                            if outcomes.iter().all(Result::is_ok) {
                                published_batches.extend(wave_base..wave_base+wave.len());
                                None
                            } else if outcomes.iter().all(|r|r.is_ok() || r.as_ref().is_err_and(is_definite_pre_execution_oom)) {
                                let mut first=None;
                                for (offset, outcome) in outcomes.into_iter().enumerate() {
                                    match outcome {
                                        Ok(())=>published_batches.push(wave_base+offset),
                                        Err(err)=>{if first.is_none() {first=Some(err);}}}
                                }
                                first
                            } else {
                                return Err(DataFlowError::Quarantined("incoming publication unconfirmed".into()));
                            }
                        }
                        Ok(_) => return Err(DataFlowError::Quarantined("incoming publication unconfirmed".into())),
                        Err(error) if is_definite_pre_execution_oom(&error) => Some(error),
                        Err(error) => return Err(DataFlowError::Quarantined(error.to_string()))};
                    if let Some(oom) = oom_error {
                        let mut rollback_ok = true;
                        for &batch_idx in &published_batches {
                            let owned = views[batch_idx].to_owned();
                            if metadata.withdraw_batch(&owned.pages).await.is_err() {
                                rollback_ok = false;
                                break;
                            }
                        }
                        if !rollback_ok {
                            return Err(DataFlowError::Quarantined(format!("incoming publication OOM rollback unconfirmed: {oom}")));
                        }
                        *publication_started=false;
                        *safe=true;
                        return Err(DataFlowError::Exhausted(format!("metadata storage full: {oom}")));
                    }
                }
                *safe=true;
            }
        }
        {
            // Preserve strict ascending pointer lock order without BTreeMap node allocations.
            let mut ptr_order: Vec<(usize, &PageHandle)> = self
                .items
                .iter()
                .map(|item| (Arc::as_ptr(&item.handle) as usize, &item.handle))
                .collect();
            ptr_order.sort_unstable_by_key(|&(ptr, _)| ptr);
            ptr_order.dedup_by_key(|(ptr, _)| *ptr);
            let mut guards = Vec::with_capacity(ptr_order.len());
            for (ptr, handle) in ptr_order {
                guards.push((ptr, handle.lock()));
            }
            let now = std::time::Instant::now();
            self.leases.reserve(self.items.len());
            for (idx, item) in self.items.iter().enumerate() {
                let ptr = Arc::as_ptr(&item.handle) as usize;
                let guard_pos = guards.binary_search_by_key(&ptr, |&(p, _)| p).unwrap();
                let page = &mut guards[guard_pos].1;
                let entry = page.replicas.get_mut(item.key.as_ref()).unwrap();
                entry.metadata_published = published_mask[idx];
                entry.mark_ready();
                entry.references().acquire()?;
                entry.touched = now;
                self.leases.push(Arc::new(ReplicaLease {
                    page: item.handle.clone(),
                    key: entry._scan_membership.key.clone(),
                    allocation: entry.allocation.clone().unwrap(),
                    heat: entry._scan_membership.heat.clone(),
                    session: std::sync::OnceLock::new(),
                    column_gate: None,
                    transport: self.store.transport.clone(),
                }));
            }
            release_pages(guards.into_iter().map(|(_, g)| g));
        }
        self.store.mark_pages_resident_in_topology_refs(
            self.items.iter().map(|item| (&item.handle.identity, item.key.as_ref())),
            self.items.len(),
        );
        if macro_enabled {
            let installed: Vec<(PageIdentity, ReplicaKey)> = self
                .items
                .iter()
                .map(|item| (item.handle.identity.clone(), item.key.as_ref().clone()))
                .collect();
            self.store
                .try_mirror_mount_and_publish_for_pages(&installed)
                .await;
        }
        self.committed=true;Ok(())
    }
}
impl Drop for IncomingReplicas {
    fn drop(&mut self) {
        if self.committed {return;}
        if !self.safe && !self.publication_started && !self.leases.is_empty() {
            self.store.deferred_releases.retain_unknown(release::DeferredOwner::Readers(
                std::mem::take(&mut self.leases)));
        }
        if !self.safe && !self.publication_started && !self.source_leases.is_empty() {
            self.store.deferred_releases.retain_unknown(release::DeferredOwner::SourceReaders(
                std::mem::take(&mut self.source_leases)));
        }
        let _wake=CanonicalWake {pages:self.items.iter().map(|i|i.handle.clone()).collect(),events:self.store.capacity_events()};
        if self.publication_started {
            let owner=adoption::PublicationOwner::failed(self.targets().map(|(page,key,allocation)|(page.clone(),key.clone(),allocation.clone())).collect());
            for item in &self.items {item.handle.lock().replicas.get_mut(item.key.as_ref()).unwrap().fail_completed_publication(owner.clone());}
            return;
        }
        let allocations:Vec<_>=self.items.iter().filter_map(|i|i.allocation.as_deref().cloned()).collect();
        let result=if self.safe {if allocations.is_empty() {Ok(())} else {self.store.transport.free_group(&allocations)}}
            else {Err(DataFlowError::Quarantined("incoming IO completion unknown".into()))};
        let deferred=matches!(&result,Err(DataFlowError::Busy(_))).then(||adoption::PublicationOwner::unpublished(self.targets().map(|(page,key,allocation)|(page.clone(),key.clone(),allocation.clone())).collect()));
        for item in &self.items {
            let mut page=item.handle.lock();
            if result.is_ok() {page.replicas.remove(item.key.as_ref());}
            else if let Some(owner)=&deferred {page.replicas.get_mut(item.key.as_ref()).unwrap().fail_completed_publication(owner.clone());}
            else {page.replicas.get_mut(item.key.as_ref()).unwrap().set_phase(ReplicaPhase::Quarantined);}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::global_param::local_transport::LocalTransport;
    struct RecordingMetadata(Mutex<Vec<Vec<usize>>>);
    #[async_trait::async_trait]
    impl crate::global_param::metadata::ReplicaMetadata for RecordingMetadata {
        async fn publish(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {panic!("incoming must batch publication")}
        async fn withdraw(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {panic!("unexpected withdrawal")}
        async fn publish_batch(&self,_:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {panic!("incoming must use request transactions")}
        async fn publish_requests(&self,requests:&[crate::global_param::metadata::Publication])->Result<Vec<Result<()>>> {
            self.0.lock().push(requests.iter().map(|request|request.pages.len()).collect());
            Ok(requests.iter().map(|_|Ok(())).collect())
        }
    }
    #[test]
    #[ignore = "explicit cold incoming preparation benchmark"]
    fn incoming_grouped_preparation_local_cost() {
        for ranks in [8,32] {for pages in [256,2048] {
            let transport=Arc::new(LocalTransport::default());
            let keys=(0..ranks).map(|rank|ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,
                pool:format!("rank-{rank}"),storage:StorageMedium::Host {numa:None,pinned:false}}}).collect::<Vec<_>>();
            for key in &keys {transport.register_location(key.location.clone(),pages,8).unwrap();}
            transport.bind_aligned_group(&keys.iter().map(|key|key.location.clone()).collect::<Vec<_>>()).unwrap();
            let store=Arc::new(ReplicaStore::new(transport.clone()));
            for round in 0..3 {
                let rows=(0..pages).rev().flat_map(|id|keys.iter().enumerate().rev().map(move |(rank,key)|
                    (PageIdentity {parameter:"resource".into(),revision:"r".into(),schema:"s".into(),component:format!("field-{rank}").into(),
                        page_id:(round*pages+id) as u64},key.clone(),8))).collect::<Vec<_>>();
                let started=std::time::Instant::now();let incoming=store.prepare_incoming(&rows).unwrap();
                let micros=started.elapsed().as_micros();
                assert_eq!(incoming.targets().len(),ranks*pages);
                let mut slots=HashMap::new();
                for (page,_,allocation) in incoming.targets() {
                    if let Some(prior)=slots.insert(page.page_id,allocation.slot) {assert_eq!(prior,allocation.slot);}
                }
                assert_eq!(slots.len(),pages);
                drop(incoming);
                for key in &keys {assert_eq!(transport.pool_usage(&key.location).unwrap().available,pages);}
                store.collect_empty();
                eprintln!("incoming_prepare ranks={ranks} pages={pages} round={round} micros={micros}");
            }
        }}
    }

    #[test]
    fn busy_first_target_stops_directory_preparation_and_preserves_capacity() {
        let transport=Arc::new(LocalTransport::default());
        let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,
            pool:"bounded-claim".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(key.location.clone(),512,8).unwrap();
        let store=Arc::new(ReplicaStore::new(transport.clone()));
        let rows=(0..512).map(|page_id|(PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"field".into(),page_id},key.clone(),8)).collect::<Vec<_>>();
        let held=store.prepare_incoming(&rows[..1]).unwrap();
        assert!(matches!(store.prepare_incoming(&rows),Err(DataFlowError::DeviceCapacity(_))));
        assert!(store.page(&rows.last().unwrap().0,false).is_err(),"conflict must stop directory lookahead");
        assert_eq!(transport.pool_usage(&key.location).unwrap().available,511);
        drop(held);assert_eq!(transport.pool_usage(&key.location).unwrap().available,512);
    }
    #[test]
    fn incoming_multiple_owners_preserve_coverage_and_mixed_cached_members() {omni_native_runtime::task::block_on(async {
        let directory=tempfile::tempdir().unwrap();let transport=Arc::new(LocalTransport::default());
        let keys=(0..4).map(|rank|ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,
            pool:format!("rank-{rank}"),storage:if rank<2 {StorageMedium::Host {numa:None,pinned:false}}
                else {StorageMedium::File {volume:"test".into()}}}}).collect::<Vec<_>>();
        for (rank,key) in keys.iter().enumerate() {
            if rank<2 {transport.register_location(key.location.clone(),3,8).unwrap();}
            else {transport.register_temporary_file_location(key.location.clone(),directory.path(),3,8,crate::global_param::FileDurability::SyncData).unwrap();}
        }
        for group in keys.chunks(2) {transport.bind_aligned_group(&group.iter().map(|key|key.location.clone()).collect::<Vec<_>>()).unwrap();}
        let store=Arc::new(ReplicaStore::new(transport.clone()));
        let rows=(0..3).rev().flat_map(|id|keys.iter().enumerate().rev().map(move |(rank,key)|
            (PageIdentity {parameter:"resource".into(),revision:"r".into(),schema:"s".into(),component:format!("field-{rank}").into(),
                page_id:(id+100*(rank/2)) as u64},key.clone(),8))).collect::<Vec<_>>();
        assert!(matches!(store.prepare_incoming(&rows[1..]),Err(DataFlowError::Invalid(_))));
        for key in &keys {assert_eq!(transport.pool_usage(&key.location).unwrap().available,3);}
        let cached=rows.iter().filter(|(_,key,_)|key.location==keys[0].location || key.location==keys[1].location).cloned().collect::<Vec<_>>();
        let mut first=store.prepare_incoming(&cached).unwrap();
        for (_,_,a) in first.targets() {assert!(matches!(transport.write_replica(a,&[3;8]),Completion::Complete));}
        first.publish().await.unwrap();drop(first);
        let mut next=store.prepare_incoming(&rows).unwrap();assert_eq!(next.targets().len(),6);assert_eq!(next.leases.len(),6);
        let mut slots=HashMap::new();
        for (page,_,a) in next.targets() {
            if let Some(slot)=slots.insert(page.page_id,a.slot) {assert_eq!(slot,a.slot);}
            assert!(matches!(transport.write_replica(a,&[9;8]),Completion::Complete));
        }
        next.publish().await.unwrap();drop(next);
        for (page,key,_) in &rows {
            assert_eq!(store.acquire(page,key).unwrap().read().unwrap(),vec![if page.page_id<100 {3}else{9};8]);
        }
        let reused=store.prepare_incoming(&rows).unwrap();assert_eq!(reused.targets().len(),0);
    })}

    #[test]
    fn incoming_source_pins_follow_physical_completion_including_drop_and_unwind() {
        use std::{future::Future,task::{Context,Poll,Waker}};
        omni_native_runtime::task::block_on(async {
            for outcome in 0..5 {
                let transport=Arc::new(LocalTransport::default());
                let key=|pool:&str|ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,
                    pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
                let source=key("source");let target=key("target");
                for key in [&source,&target] {transport.register_location(key.location.clone(),1,8).unwrap();}
                let store=Arc::new(ReplicaStore::new(transport.clone()));
                let page=PageIdentity {parameter:"resource".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:1};
                let reader=Arc::new(store.initialize(&page,&source,&[7;8]).await.unwrap());
                let references=reader.allocation().content().clone();
                let mut incoming=store.prepare_incoming(&[(page.clone(),target.clone(),8)]).unwrap();
                incoming.arm_with_sources([reader]);
                match outcome {
                    0=>{incoming.complete_io(Completion::Complete).unwrap();drop(incoming);},
                    1=>{assert!(incoming.complete_io(Completion::FailedSafe("fenced failure".into())).is_err());drop(incoming);},
                    2=>{assert!(matches!(incoming.complete_io(Completion::Unknown("no fence".into())),Err(DataFlowError::Quarantined(_))));drop(incoming);},
                    3=>{
                        let mut operation=Box::pin(async move {
                            std::future::pending::<()>().await;
                            incoming.complete_io(Completion::Complete)
                        });
                        assert!(matches!(operation.as_mut().poll(&mut Context::from_waker(Waker::noop())),Poll::Pending));
                        drop(operation);
                    },
                    _=>assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                        let _owner=incoming;panic!("transport unwound after IO admission");
                    })).is_err())}
                let unknown=outcome>=2;
                assert_eq!(references.count(),u32::from(unknown),"only a physical fence releases source pins");
                assert_eq!(transport.pool_usage(&target.location).unwrap().available,usize::from(!unknown));
                if unknown {
                    assert!(store.evict(&page,&source).await.is_err());
                    assert!(matches!(store.deferred_releases.drain().await,Err(DataFlowError::Quarantined(_))));
                    assert_eq!(references.count(),1);
                } else {
                    assert_eq!(store.deferred_releases.drain().await.unwrap(),0);
                    store.evict(&page,&source).await.unwrap();
                }
            }
        });
    }

    #[test]
    fn fenced_unpublished_busy_retries_without_any_metadata_withdrawal() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let metadata=Arc::new(RecordingMetadata(Mutex::default()));
        let store=Arc::new(ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone())));
        let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"busy".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(key.location.clone(),1,8).unwrap();
        let page=PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:1};
        let mut incoming=store.prepare_incoming(&[(page.clone(),key.clone(),8)]).unwrap();
        let allocation=incoming.targets().next().unwrap().2.clone();
        incoming.arm();incoming.fenced();
        let retained=transport.retain_allocations(&[allocation],&[0]).unwrap();drop(incoming);
        assert_eq!(store.reap_publications().await.unwrap(),0);assert_eq!(transport.pool_usage(&key.location).unwrap().available,0);
        drop(retained);assert_eq!(store.reap_publications().await.unwrap(),1);
        assert_eq!(transport.pool_usage(&key.location).unwrap().available,1);assert!(store.snapshot(&page).unwrap().is_empty());
        assert!(metadata.0.lock().is_empty());
    })}

    #[test]
    fn unknown_incoming_without_publication_owner_blocks_terminal_drain() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=Arc::new(ReplicaStore::new(transport.clone()));
        let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"unknown-incoming".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(key.location.clone(),1,8).unwrap();
        let page=PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:1};
        let mut incoming=store.prepare_incoming(&[(page,key.clone(),8)]).unwrap();incoming.arm();drop(incoming);
        assert_eq!(store.reap_publications().await.unwrap(),0);
        assert!(matches!(store.drain_publications().await,Err(DataFlowError::Quarantined(_))));
        assert_eq!(transport.pool_usage(&key.location).unwrap().available,0);
    })}

    struct MalformedAllocation {local:LocalTransport,kind:usize}
    impl Transport for MalformedAllocation {
        fn allocate_group(&self,requests:&[(Location,usize,usize)])->Result<Vec<Vec<Allocation>>> {
            let mut requests=requests.to_vec();
            match self.kind {
                0=>{requests.pop();}, // missing outer group
                1=>requests[0].2-=1, // short inner group
                2=>requests[0].2+=1, // surplus allocation
                3=>requests.push(requests[0].clone()), // surplus outer group
                _=>()}
            let mut allocations=self.local.allocate_group(&requests)?;
            match self.kind {
                4=>allocations.swap(0,1), // correct counts, wrong pool grouping
                5=>allocations[0][0].bytes+=1,
                6=>allocations[0][1]=allocations[0][0].clone(),
                _=>()}
            Ok(allocations)
        }
        fn free_group(&self,_:&[Allocation])->Result<()> {panic!("malformed owner cannot prove safe release")}
    }
    #[test]
    fn malformed_incoming_allocation_keeps_original_transport_and_unknown_owner() {omni_native_runtime::task::block_on(async {
        for kind in 0..7 {
            let transport=Arc::new(MalformedAllocation {local:LocalTransport::default(),kind});
            let store=Arc::new(ReplicaStore::new(transport.clone()));
            let keys:Vec<_>=["first","second"].into_iter().map(|pool|ReplicaKey {layout:"rows".into(),
                location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}}).collect();
            for key in &keys {transport.local.register_location(key.location.clone(),8,8).unwrap();}
            let rows:Vec<_>=keys.iter().enumerate().flat_map(|(component,key)|(0..2).map(move |page_id|
                (PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:component.to_string().into(),page_id},key.clone(),8))).collect();
            let owners=Arc::strong_count(&transport);
            assert!(matches!(store.prepare_incoming(&rows),Err(DataFlowError::Quarantined(_))),"malformed kind {kind}");
            assert_eq!(Arc::strong_count(&transport),owners+1,"retain the original physical owner");
            let available:Vec<_>=keys.iter().map(|key|transport.local.pool_usage(&key.location).unwrap().available).collect();
            assert!(available.iter().any(|available|*available<8));
            assert_eq!(store.reap_publications().await.unwrap(),0);
            assert!(matches!(store.drain_publications().await,Err(DataFlowError::Quarantined(_))));
            for (key,available) in keys.iter().zip(available) {assert_eq!(transport.local.pool_usage(&key.location).unwrap().available,available);}
        }
    })}

    struct UncertainFree {local:LocalTransport,calls:std::sync::atomic::AtomicUsize}
    impl Transport for UncertainFree {
        fn allocate_group(&self,requests:&[(Location,usize,usize)])->Result<Vec<Vec<Allocation>>> {self.local.allocate_group(requests)}
        fn free_group(&self,_:&[Allocation])->Result<()> {
            let call=self.calls.fetch_add(1,std::sync::atomic::Ordering::AcqRel);
            if call==0 {Err(DataFlowError::Busy("confirmed unchanged".into()))}
            else {Err(DataFlowError::Quarantined("physical free unconfirmed".into()))}
        }
    }
    #[test]
    fn physical_unknown_during_deferred_free_stops_retries_and_terminal_success() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(UncertainFree {local:LocalTransport::default(),calls:std::sync::atomic::AtomicUsize::new(0)});
        let store=Arc::new(ReplicaStore::new(transport.clone()));
        let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"unknown".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.local.register_location(key.location.clone(),1,8).unwrap();
        let page=PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:1};
        drop(store.prepare_incoming(&[(page,key.clone(),8)]).unwrap());
        assert!(matches!(store.reap_publications().await,Err(DataFlowError::Quarantined(_))));
        assert_eq!(store.reap_publications().await.unwrap(),0);
        assert!(matches!(store.drain_publications().await,Err(DataFlowError::Quarantined(_))));
        assert_eq!(transport.calls.load(std::sync::atomic::Ordering::Acquire),2);
        assert_eq!(transport.local.pool_usage(&key.location).unwrap().available,0);
    })}

    #[test]
    fn one_incoming_request_publishes_components_in_one_transaction() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"target".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(key.location.clone(),28,8).unwrap();
        let metadata=Arc::new(RecordingMetadata(Mutex::new(Vec::new())));
        let store=Arc::new(ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone())));
        let rows:Vec<_>=(0..28).map(|component|(PageIdentity {parameter:if component==27 {"other"} else {"kv"}.into(),revision:"r".into(),schema:"s".into(),component:component.to_string().into(),page_id:1},key.clone(),8)).collect();
        let mut incoming=store.prepare_incoming(&rows).unwrap();
        for (_,_,allocation) in incoming.targets() {assert!(matches!(transport.write_replica(&allocation,&[1;8]),Completion::Complete));}
        incoming.publish().await.unwrap();
        assert_eq!(*metadata.0.lock(),vec![vec![27,1]]);
    }) }
    #[test]
    fn canonical_wait_ticket_observes_safe_rollback_and_unknown_without_false_release() {
        for unknown in [false,true] {
            let transport=Arc::new(LocalTransport::default());let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"target".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
            transport.register_location(key.location.clone(),1,8).unwrap();let store=Arc::new(ReplicaStore::new(transport.clone()));
            let rows=vec![(PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:1},key.clone(),8)];
            let mut first=store.prepare_incoming(&rows).unwrap();
            let ticket=match store.prepare_incoming(&rows) {Err(DataFlowError::DeviceCapacity(ticket))=>ticket,_=>panic!("expected exact canonical wait")};
            assert!(ticket.unchanged());if unknown {first.arm();}drop(first);assert!(!ticket.unchanged());
            if unknown {assert!(matches!(store.prepare_incoming(&rows),Err(DataFlowError::Transfer(_))));assert_eq!(transport.pool_usage(&key.location).unwrap().available,0);}
            else {assert_eq!(transport.pool_usage(&key.location).unwrap().available,1);assert!(store.prepare_incoming(&rows).is_ok());}
        }
    }
    #[test]
    fn incoming_seventy_thousand_targets_reserve_all_pools_before_any_wave() {
        let transport=Arc::new(LocalTransport::default());let store=Arc::new(ReplicaStore::new(transport.clone()));
        let keys:Vec<_>=(0..2).map(|index|ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:format!("large-{index}"),storage:StorageMedium::Host {numa:None,pinned:false}}}).collect();
        for key in &keys {transport.register_location(key.location.clone(),35000,8).unwrap();}
        let rows:Vec<_>=keys.iter().enumerate().flat_map(|(component,key)|(0..35000).map(move |id|
            (PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:component.to_string().into(),page_id:id},key.clone(),8))).collect();
        let blocker=transport.allocate_replica(&keys[1].location,8).unwrap();
        assert!(matches!(store.prepare_incoming(&rows),Err(DataFlowError::Capacity(_))));
        assert_eq!(transport.pool_usage(&keys[0].location).unwrap().available,35000,"failed aggregate admission must not occupy the other pool");
        transport.free_replica(&blocker).unwrap();
        let incoming=store.prepare_incoming(&rows).unwrap();assert_eq!(incoming.targets().len(),70000);
        for key in &keys {assert_eq!(transport.pool_usage(&key.location).unwrap().available,0);}
        // Cancellation before submission rolls the entire original group back.
        drop(incoming);for key in &keys {assert_eq!(transport.pool_usage(&key.location).unwrap().available,35000);}
        let mut incoming=store.prepare_incoming(&rows).unwrap();incoming.arm();drop(incoming);
        for key in &keys {assert_eq!(transport.pool_usage(&key.location).unwrap().available,0,"unfenced IO cannot release any wave");}
    }
    #[test]
    fn incoming_whole_group_capacity_rollback_canonical_reuse_and_publish() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"remote".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(key.location.clone(),300,8).unwrap();let store=Arc::new(ReplicaStore::new(transport.clone()));let rows:Vec<_>=(0..300).map(|id|(PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:id},key.clone(),8)).collect();
        let held=transport.allocate_replica(&key.location,8).unwrap();
        assert!(matches!(store.prepare_incoming(&rows),Err(DataFlowError::Capacity(_))));
        transport.free_replica(&held).unwrap();
        let mut incoming=store.prepare_incoming(&rows).unwrap();
        assert!(matches!(store.prepare_incoming(&rows[..1]),Err(DataFlowError::DeviceCapacity(_))));
        for (_,_,a) in incoming.targets() {assert!(matches!(transport.write_replica(&a,&[55;8]),Completion::Complete));}
        incoming.arm();assert!(incoming.publish().await.is_err());incoming.fenced();incoming.publish().await.unwrap();
        // A stale descriptor cannot overwrite content after publication. The
        // same original slot admits readers and is reusable only after eviction.
        for (_,_,allocation) in incoming.targets() {
            assert!(!allocation.writable());
            assert!(matches!(transport.write_replica(allocation,&[99;8]),Completion::FailedSafe(_)));
            assert_eq!(transport.read_replica(allocation).unwrap(),vec![55;8]);
        }
        incoming.publish().await.unwrap(); // completed publication is idempotent
        let reused=store.prepare_incoming(&rows).unwrap();assert!(reused.targets().len()==0);
        assert_eq!(store.acquire(&rows[0].0,&key).unwrap().read().unwrap(),vec![55;8]);drop(reused);drop(incoming);
        for (page,_,_) in &rows {store.evict(page,&key).await.unwrap();}
        assert_eq!(transport.allocate_replicas(&key.location,8,300).unwrap().len(),300);
    }) }
}

#[cfg(test)]
mod descriptor_tests {
    use super::*;
    #[test]
    fn incoming_uses_canonical_identity_allocation_and_pool_geometry() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(crate::global_param::local_transport::LocalTransport::default());
        let store=Arc::new(ReplicaStore::new(transport.clone()));
        let key=|pool:&str|ReplicaKey {layout:pool.into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let a=key("a");let b=key("b");
        transport.register_location(a.location.clone(),3,8).unwrap();
        transport.register_location(b.location.clone(),3,16).unwrap();
        let page=|id|PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id};
        drop(store.initialize(&page(1),&a,&[9;8]).await.unwrap());
        let rows=vec![(page(3),b.clone(),16),(page(1),a.clone(),8),(page(2),a.clone(),8),(page(1),b.clone(),16)];
        let mut incoming=store.prepare_incoming(&rows).unwrap();
        assert_eq!(incoming.targets().len(),3);assert_eq!(incoming.leases.len(),1);
        for (item,(identity,key,descriptor)) in incoming.items.iter().zip(incoming.targets()) {
            assert!(std::ptr::eq(identity,&item.handle.identity));
            assert!(std::ptr::eq(key,item.key.as_ref()));
            assert!(std::ptr::eq(descriptor,item.allocation.as_deref().unwrap()));
            let canonical=store.page(&item.handle.identity,false).unwrap();
            assert!(Arc::ptr_eq(&item.handle,&canonical));
            let guard=canonical.lock();let allocation=guard.replicas[item.key.as_ref()].allocation.as_ref().unwrap();
            assert!(Arc::ptr_eq(item.allocation.as_ref().unwrap(),allocation));
            assert_eq!(allocation.bytes,if *item.key==a {8} else {16});
        }
        for (_,_,allocation) in incoming.targets() {
            assert!(matches!(transport.write_replica(&allocation,&vec![7;allocation.bytes]),Completion::Complete));
        }
        incoming.arm();incoming.fenced();incoming.publish().await.unwrap();drop(incoming);
        for (page,key,bytes) in rows {
            let lease=store.acquire(&page,&key).unwrap();
            assert_eq!(lease.allocation().bytes,bytes);
            assert_eq!(lease.read().unwrap(),vec![if page.page_id==1 && key==a {9} else {7};bytes]);
        }
        // A rejected mixed-size pool batch must not consume any free slots.
        let before=transport.pool_usage(&a.location).unwrap().available;
        assert!(matches!(store.prepare_incoming(&[(page(10),a.clone(),8),(page(11),a.clone(),16)]),Err(DataFlowError::Invalid(_))));
        assert_eq!(transport.pool_usage(&a.location).unwrap().available,before);
    })}
    struct OomMetadata;
    #[async_trait::async_trait]
    impl crate::global_param::metadata::ReplicaMetadata for OomMetadata {
        async fn publish(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {
            Err(DataFlowError::Metadata("OOM command not allowed when used memory > 'maxmemory'.".into()))
        }
        async fn withdraw(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {Ok(())}
        async fn publish_batch(&self,_:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {
            Err(DataFlowError::Metadata("OOM command not allowed when used memory > 'maxmemory'.".into()))
        }
        async fn publish_requests(&self,requests:&[crate::global_param::metadata::Publication])->Result<Vec<Result<()>>> {
            Ok(requests.iter().map(|_|Err(DataFlowError::Metadata("OOM command not allowed when used memory > 'maxmemory'.".into()))).collect())
        }
    }
    #[test]
    fn definite_redis_oom_on_first_wave_frees_incoming_slots_without_quarantine() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(crate::global_param::local_transport::LocalTransport::default());
        let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"oom".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(key.location.clone(),4,8).unwrap();
        let store=Arc::new(ReplicaStore::with_metadata(transport.clone(),Some(Arc::new(OomMetadata))));let page=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:1};
        let mut incoming=store.prepare_incoming(&[(page.clone(),key.clone(),8)]).unwrap();
        assert_eq!(transport.pool_usage(&key.location).unwrap().available,3);
        incoming.arm();incoming.fenced();
        let err=incoming.publish().await.unwrap_err();
        assert!(matches!(err,DataFlowError::Exhausted(_)),"{err:?}");
        drop(incoming);
        assert_eq!(transport.pool_usage(&key.location).unwrap().available,4,"definite pre-execution Redis OOM must free physical slots cleanly");
        assert!(store.snapshot(&page).unwrap().is_empty());
    })}
    #[test]
    fn staged_reservation_allocates_once_skips_written_layers_and_drops_cleanly_on_abort() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(crate::global_param::local_transport::LocalTransport::default());
        let l0=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"layer0".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let l1=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"layer1".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(l0.location.clone(),4,8).unwrap();
        transport.register_location(l1.location.clone(),4,8).unwrap();
        let store=Arc::new(ReplicaStore::new(transport.clone()));
        let p0=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"l0".into(),page_id:1};
        let p1=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"l1".into(),page_id:1};

        // 1. Allocate all layers once; write stage 0 only, then abort/drop -> all slots returned.
        {
            let incoming=store.prepare_incoming(&[(p0.clone(),l0.clone(),8),(p1.clone(),l1.clone(),8)]).unwrap();
            assert_eq!(transport.pool_usage(&l0.location).unwrap().available,3);
            assert_eq!(transport.pool_usage(&l1.location).unwrap().available,3);
            let mut res=StagedIncomingReservation::new(incoming);
            assert!(res.contains_target(&p0,&l0));
            assert!(res.contains_target(&p1,&l1));
            res.arm().unwrap();
            res.fenced();
            res.mark_written([(p0.clone(),l0.clone())]);
            assert!(res.is_written(&p0,&l0));
            assert!(!res.is_written(&p1,&l1));
            assert!(!res.all_written());
            // Not visible as Ready before commit (still in Writing phase).
            assert_eq!(store.snapshot(&p0).unwrap()[0].phase, ReplicaPhase::Writing);
            assert!(store.acquire_available_batch(&[(p0.clone(),l0.clone())]).unwrap()[0].is_none());
        }
        assert_eq!(transport.pool_usage(&l0.location).unwrap().available,4);
        assert_eq!(transport.pool_usage(&l1.location).unwrap().available,4);

        // 2. Allocate once; stage 0 writes p0, foreground Decode adopts reservation,
        //    skips already-written p0, completes only p1, and atomically publishes both.
        let incoming=store.prepare_incoming(&[(p0.clone(),l0.clone(),8),(p1.clone(),l1.clone(),8)]).unwrap();
        let res=Arc::new(Mutex::new(StagedIncomingReservation::new(incoming)));
        let mut lpages=HashSet::new();lpages.insert(p0.logical_key());
        let reg_id = store.register_staged_reservation(res.clone());
        assert!(store.has_live_staged_reservation(reg_id));
        // Cross-IP PP stage 1 arriving on a different stream_id finds the SAME reservation by logical page key.
        let (found_id, found_res)=store.find_staged_reservation_for_pages(&lpages).expect("second PP IP must share reservation");
        assert_eq!(found_id, reg_id);
        assert!(Arc::ptr_eq(&found_res, &res));
        {
            let mut g=res.lock();
            g.arm().unwrap();g.fenced();
            g.mark_written([(p0.clone(),l0.clone())]);
            assert!(!g.all_written());
        }
        let adopted=store.adopt_staged_reservation_for_rows(&[(p0.clone(),l0.clone(),8),(p1.clone(),l1.clone(),8)]).expect("foreground Decode must adopt partial staged reservation");
        // Once adopted by Decode, it is removed from the preload TTL registry so
        // preload timeout expiry can never touch or drop Decode's live reservation.
        assert!(!store.has_live_staged_reservation(reg_id));
        assert_eq!(store.expire_staged_reservations(std::time::Duration::ZERO), 0);
        let unwritten=adopted.lock().unwritten_targets();
        assert_eq!(unwritten.len(), 1);
        assert_eq!(unwritten[0].0, p1);
        {
            let mut g=adopted.lock();
            g.arm().unwrap();g.fenced();
            g.mark_written([(p1.clone(),l1.clone())]);
            assert!(g.all_written());
        }
        let mut inc=adopted.lock().take_incoming().unwrap();
        inc.publish().await.unwrap();
        assert_eq!(store.snapshot(&p0).unwrap()[0].phase, ReplicaPhase::Ready);
        assert_eq!(store.snapshot(&p1).unwrap()[0].phase, ReplicaPhase::Ready);
    })}

    #[test]
    fn staged_reservation_supports_subset_adoption_and_in_flight_wave_takeover() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(crate::global_param::local_transport::LocalTransport::for_endpoint("local",1).unwrap());
        let l0=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"l0".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let l1=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"l1".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(l0.location.clone(),4,8).unwrap();
        transport.register_location(l1.location.clone(),4,8).unwrap();
        let store=Arc::new(ReplicaStore::new(transport));
        let p0=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"l0".into(),page_id:1};
        let p1=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"l1".into(),page_id:1};
        let p2=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"l0".into(),page_id:2};
        let p3=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"l1".into(),page_id:2};
        let incoming=store.prepare_incoming(&[(p0.clone(),l0.clone(),8),(p1.clone(),l1.clone(),8)]).unwrap();
        let res=Arc::new(Mutex::new(StagedIncomingReservation::new(incoming)));
        let _reg_id = store.register_staged_reservation(res.clone());
        // While a stage wave is in flight, adoption returns None and sets takeover_requested.
        res.lock().begin_wave().unwrap();
        let superset=vec![(p0.clone(),l0.clone(),8),(p1.clone(),l1.clone(),8),(p2.clone(),l0.clone(),8),(p3.clone(),l1.clone(),8)];
        assert!(store.adopt_staged_reservation_for_rows(&superset).is_none());
        assert!(res.lock().takeover_requested());
        assert!(res.lock().begin_wave().is_err(), "new background waves must stop once takeover is requested");
        // Once the in-flight wave finishes, subset adoption succeeds immediately.
        res.lock().mark_written([(p0.clone(),l0.clone())]);
        res.lock().end_wave();
        let adopted=store.adopt_staged_reservation_for_rows(&superset).expect("superset Decode request must adopt staged prefix reservation");
        assert_eq!(adopted.lock().unwritten_targets().len(), 1);
        let mut inc=adopted.lock().take_incoming().unwrap();
        inc.publish().await.unwrap();
        assert_eq!(store.snapshot(&p0).unwrap()[0].phase, ReplicaPhase::Ready);
        assert_eq!(store.snapshot(&p1).unwrap()[0].phase, ReplicaPhase::Ready);
    })}

    #[test]
    fn staged_source_registry_exports_unpublished_private_slot_without_ready_visibility() { omni_native_runtime::task::block_on(async {
        let pools = Arc::new(crate::memory::MemoryPools::default());
        let loc = Location {endpoint:"local".into(),epoch:1,pool:"layer0".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        pools.register_host(loc.clone(), 4, 8).unwrap();
        struct PoolTransport(Arc<crate::memory::MemoryPools>);
        impl Transport for PoolTransport {
            fn capacity_events(&self) -> Option<Arc<crate::memory::CapacityEvents>> { Some(self.0.capacity_events()) }
            fn allocate_replicas(&self, l: &Location, b: usize, n: usize) -> Result<Vec<Allocation>> { self.0.allocate_batch(l, b, n) }
            fn allocate_replica(&self, l: &Location, b: usize) -> Result<Allocation> { Ok(self.0.allocate_batch(l, b, 1)?.remove(0)) }
            fn allocate_group(&self, r: &[(Location, usize, usize)]) -> Result<Vec<Vec<Allocation>>> { self.0.allocate_group(r) }
            fn allocate_requests(&self, l: &Location, b: usize, c: &[usize]) -> Result<Vec<Result<Vec<Allocation>>>> { self.0.allocate_requests(l, b, c) }
            fn free_group(&self, a: &[Allocation]) -> Result<()> { self.0.free_group(a) }
            fn write_replica(&self, a: &Allocation, b: &[u8]) -> Completion { self.0.write(a, b) }
            fn copy_replicas_async(self: Arc<Self>, c: Vec<(Allocation, Allocation)>) -> std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
                Box::pin(async move { self.0.copy_batch_async(&c).await })
            }
            fn free_replicas(&self, a: &[Allocation]) -> Result<()> { self.0.free_batch(a) }
            fn free_replica(&self, a: &Allocation) -> Result<()> { self.0.free_batch(std::slice::from_ref(a)) }
            fn read_replica(&self, a: &Allocation) -> Result<Vec<u8>> { self.0.read(a) }
            fn retain_allocations(&self, a: &[Allocation], i: &[usize]) -> Result<crate::memory::AllocationRetention> { self.0.retain_allocations(a, i) }
            fn pool_usage(&self, l: &Location) -> Result<crate::memory::PoolUsage> { self.0.usage(l) }
        }
        let transport: Arc<dyn Transport> = Arc::new(PoolTransport(pools.clone()));
        let store = Arc::new(ReplicaStore::new(transport.clone()));
        let key = ReplicaKey {layout: "full".into(), location: loc.clone()};
        let page = PageIdentity {parameter: "p".into(), revision: "r".into(), schema: "s".into(), component: "l0".into(), page_id: 7};
        let owner = crate::lifecycle::OwnerToken {epoch: 1, id: 9};
        let alloc = pools.allocate_batch(&loc, 8, 1).unwrap().remove(0);
        assert!(matches!(pools.write(&alloc, &[42u8; 8]), Completion::Complete));
        let desc = crate::global_param::metadata::redis::PublishedReplica::from_allocation(&key, &alloc).unwrap();
        let retention = pools.retain_allocations(std::slice::from_ref(&alloc), &[0]).unwrap();

        store.register_staged_sources(owner, 100, vec![(page.clone(), key.clone(), alloc.clone(), desc.clone(), retention)]);
        // Never visible as Ready in PageDirectory!
        assert!(matches!(store.snapshot(&page), Err(DataFlowError::NotFound(_))));
        assert!(store.acquire(&page, &key).is_err());
        // Ready-bytes hint & staged export lease resolve cleanly.
        assert_eq!(store.ready_bytes_published_hint(&page, &key).unwrap(), 8);
        let lease = store.acquire_staged_source(&page, &key, &desc).expect("staged source must acquire");
        assert_eq!(pools.read(lease.allocation()).unwrap(), vec![42u8; 8]);
        // While staged source is registered/leased, physical slot cannot be freed prematurely.
        assert!(pools.free_batch(std::slice::from_ref(&alloc)).is_err());
        assert_eq!(store.clear_staged_sources_for_request(owner, 100), 1);
        // Even after registry clear, an in-flight lease still pins the slot until dropped!
        assert!(pools.free_batch(std::slice::from_ref(&alloc)).is_err());
        drop(lease);
        // Once both registry entry and in-flight lease are dropped, slot frees cleanly.
        pools.free_batch(std::slice::from_ref(&alloc)).unwrap();
        assert_eq!(pools.usage(&loc).unwrap().available, 4);
    })}

    #[test]
    fn staged_reservation_splits_independent_dp_replica_for_foreground_adoption() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(crate::global_param::local_transport::LocalTransport::for_endpoint("local",1).unwrap());
        let dp0=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"dp0".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let dp1=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"dp1".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(dp0.location.clone(),4,8).unwrap();
        transport.register_location(dp1.location.clone(),4,8).unwrap();
        let store=Arc::new(ReplicaStore::new(transport));
        let p0=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"l0".into(),page_id:1};
        let p1=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"l1".into(),page_id:1};
        let incoming=store.prepare_incoming(&[
            (p0.clone(),dp0.clone(),8),(p1.clone(),dp0.clone(),8),
            (p0.clone(),dp1.clone(),8),(p1.clone(),dp1.clone(),8),
        ]).unwrap();
        let res=Arc::new(Mutex::new(StagedIncomingReservation::new(incoming)));
        res.lock().mark_written([(p0.clone(),dp0.clone()),(p0.clone(),dp1.clone())]);
        let reg_id = store.register_staged_reservation(res.clone());
        // DP replica 0 arrives asking only for dp0's rows: must extract dp0 (reusing p0) while leaving dp1 intact!
        let dp0_rows=vec![(p0.clone(),dp0.clone(),8),(p1.clone(),dp0.clone(),8)];
        let adopted_dp0=store.adopt_staged_reservation_for_rows(&dp0_rows).expect("dp0 must extract its slice");
        assert_eq!(adopted_dp0.lock().unwritten_targets().len(), 1);
        assert_eq!(adopted_dp0.lock().unwritten_targets()[0].0, p1);
        // DP1 slice remains live in the registry and can be adopted independently!
        let dp1_rows=vec![(p0.clone(),dp1.clone(),8),(p1.clone(),dp1.clone(),8)];
        let adopted_dp1=store.adopt_staged_reservation_for_rows(&dp1_rows).expect("dp1 must adopt its remaining slice");
        assert_eq!(adopted_dp1.lock().unwritten_targets().len(), 1);
        assert!(!store.has_live_staged_reservation(reg_id));
        let mut inc0=adopted_dp0.lock().take_incoming().unwrap();
        inc0.publish().await.unwrap();
        let mut inc1=adopted_dp1.lock().take_incoming().unwrap();
        inc1.publish().await.unwrap();
        assert_eq!(store.snapshot(&p0).unwrap().len(), 2);
        assert_eq!(store.snapshot(&p1).unwrap().len(), 2);
    })}

    #[test]
    fn export_source_batch_prefers_active_staged_source_over_busy_unpublished_entry() { omni_native_runtime::task::block_on(async {
        let pools = Arc::new(crate::memory::MemoryPools::default());
        let loc = Location {endpoint:"local".into(),epoch:1,pool:"layer0".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        pools.register_host(loc.clone(), 4, 8).unwrap();
        struct PoolTransport(Arc<crate::memory::MemoryPools>);
        impl Transport for PoolTransport {
            fn capacity_events(&self) -> Option<Arc<crate::memory::CapacityEvents>> { Some(self.0.capacity_events()) }
            fn allocate_replicas(&self, l: &Location, b: usize, n: usize) -> Result<Vec<Allocation>> { self.0.allocate_batch(l, b, n) }
            fn allocate_replica(&self, l: &Location, b: usize) -> Result<Allocation> { Ok(self.0.allocate_batch(l, b, 1)?.remove(0)) }
            fn allocate_group(&self, r: &[(Location, usize, usize)]) -> Result<Vec<Vec<Allocation>>> { self.0.allocate_group(r) }
            fn allocate_requests(&self, l: &Location, b: usize, c: &[usize]) -> Result<Vec<Result<Vec<Allocation>>>> { self.0.allocate_requests(l, b, c) }
            fn free_group(&self, a: &[Allocation]) -> Result<()> { self.0.free_group(a) }
            fn write_replica(&self, a: &Allocation, b: &[u8]) -> Completion { self.0.write(a, b) }
            fn copy_replicas_async(self: Arc<Self>, c: Vec<(Allocation, Allocation)>) -> std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
                Box::pin(async move { self.0.copy_batch_async(&c).await })
            }
            fn free_replicas(&self, a: &[Allocation]) -> Result<()> { self.0.free_batch(a) }
            fn free_replica(&self, a: &Allocation) -> Result<()> { self.0.free_batch(std::slice::from_ref(a)) }
            fn read_replica(&self, a: &Allocation) -> Result<Vec<u8>> { self.0.read(a) }
            fn retain_allocations(&self, a: &[Allocation], i: &[usize]) -> Result<crate::memory::AllocationRetention> { self.0.retain_allocations(a, i) }
            fn pool_usage(&self, l: &Location) -> Result<crate::memory::PoolUsage> { self.0.usage(l) }
        }
        let transport: Arc<dyn Transport> = Arc::new(PoolTransport(pools.clone()));
        let store = Arc::new(ReplicaStore::new(transport));
        let metadata = crate::global_param::metadata::redis::RedisMetadata::new_local("staged-export-race").unwrap();
        let key = ReplicaKey {layout: "full".into(), location: loc.clone()};
        let page = PageIdentity {parameter: "p".into(), revision: "r".into(), schema: "s".into(), component: "l0".into(), page_id: 9};
        let owner = crate::lifecycle::OwnerToken {epoch: 1, id: 12};
        // Simulate an in-flight publish placeholder (`Writing` -> `Busy`) in PageDirectory
        // while the pre-publish staged source for the same page is still live and
        // Redis metadata has not yet observed the published row.
        let _writing = store.prepare_incoming(&[(page.clone(), key.clone(), 8)]).unwrap();
        let alloc = pools.allocate_batch(&loc, 8, 1).unwrap().remove(0);
        assert!(matches!(pools.write(&alloc, &[77u8; 8]), Completion::Complete));
        let desc = crate::global_param::metadata::redis::PublishedReplica::from_allocation(&key, &alloc).unwrap();
        let retention = pools.retain_allocations(std::slice::from_ref(&alloc), &[0]).unwrap();
        store.register_staged_sources(owner, 200, vec![(page.clone(), key.clone(), alloc.clone(), desc.clone(), retention)]);
        let leases = store
            .acquire_export_source_batch(&[(page.clone(), key.clone(), desc.clone())], &metadata)
            .await
            .expect("staged source must succeed instead of failing with Stale during publish transition");
        assert_eq!(leases.len(), 1);
        assert_eq!(pools.read(leases[0].allocation()).unwrap(), vec![77u8; 8]);
    })}

    #[test]
    fn staged_reservation_isolates_concurrent_streams_and_shared_prefixes_and_restores_on_rollback() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(crate::global_param::local_transport::LocalTransport::for_endpoint("local",1).unwrap());
        let l0=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"l0".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let l1=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"l1".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(l0.location.clone(),8,8).unwrap();
        transport.register_location(l1.location.clone(),8,8).unwrap();
        let store=Arc::new(ReplicaStore::new(transport.clone()));
        let page=|comp:&str, id:u64| PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:comp.into(),page_id:id};

        // Two concurrent Prefill instances register independent reservations;
        // monotonically unique IDs prevent cross-Prefill stream_id collisions.
        let inc_a = store.prepare_incoming(&[(page("l0",1),l0.clone(),8),(page("l1",1),l1.clone(),8),(page("l0",2),l0.clone(),8),(page("l1",2),l1.clone(),8)]).unwrap();
        let res_a = Arc::new(Mutex::new(StagedIncomingReservation::new(inc_a)));
        let id_a = store.register_staged_reservation(res_a.clone());

        let inc_b = store.prepare_incoming(&[(page("l0",3),l0.clone(),8),(page("l1",3),l1.clone(),8)]).unwrap();
        let res_b = Arc::new(Mutex::new(StagedIncomingReservation::new(inc_b)));
        let id_b = store.register_staged_reservation(res_b.clone());
        assert_ne!(id_a, id_b);
        assert!(store.has_live_staged_reservation(id_a));
        assert!(store.has_live_staged_reservation(id_b));

        // Shared-prefix lookup ({page 1}) must NOT falsely match reservation A ({page 1, page 2}).
        let prefix_only: HashSet<_> = [page("l0",1).logical_key()].into_iter().collect();
        assert!(store.find_staged_reservation_for_pages(&prefix_only).is_none());
        // Exact logical page set ({page 1, page 2}) matches reservation A (cross-IP PP share).
        let exact_a: HashSet<_> = [page("l0",1).logical_key(), page("l0",2).logical_key()].into_iter().collect();
        let (found_id, found_res) = store.find_staged_reservation_for_pages(&exact_a).expect("exact PP match must succeed");
        assert_eq!(found_id, id_a);
        assert!(Arc::ptr_eq(&found_res, &res_a));

        // Adopting & rolling back via restore_staged_reservation keeps written progress intact.
        res_b.lock().mark_written([(page("l0",3), l0.clone())]);
        let rows_b = vec![(page("l0",3),l0.clone(),8),(page("l1",3),l1.clone(),8)];
        let adopted_b = store.adopt_staged_reservation_for_rows(&rows_b).expect("adopt B");
        assert!(!store.has_live_staged_reservation(id_b));
        store.restore_staged_reservation(adopted_b);
        let re_adopted_b = store.adopt_staged_reservation_for_rows(&rows_b).expect("re-adopt restored B");
        assert_eq!(re_adopted_b.lock().written_count(), 1);
        drop(re_adopted_b);
        store.remove_staged_reservation(id_a);
        drop(res_a);
        drop(res_b);
        drop(found_res);
        assert_eq!(transport.pool_usage(&l0.location).unwrap().available, 8);
        assert_eq!(transport.pool_usage(&l1.location).unwrap().available, 8);
    })}

    #[test]
    fn staged_source_registry_supports_concurrent_requests_without_clobbering() { omni_native_runtime::task::block_on(async {
        let pools = Arc::new(crate::memory::MemoryPools::default());
        let loc = Location {endpoint:"local".into(),epoch:1,pool:"layer0".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        pools.register_host(loc.clone(), 4, 8).unwrap();
        struct PoolTransport(Arc<crate::memory::MemoryPools>);
        impl Transport for PoolTransport {
            fn capacity_events(&self) -> Option<Arc<crate::memory::CapacityEvents>> { Some(self.0.capacity_events()) }
            fn allocate_replicas(&self, l: &Location, b: usize, n: usize) -> Result<Vec<Allocation>> { self.0.allocate_batch(l, b, n) }
            fn allocate_replica(&self, l: &Location, b: usize) -> Result<Allocation> { Ok(self.0.allocate_batch(l, b, 1)?.remove(0)) }
            fn allocate_group(&self, r: &[(Location, usize, usize)]) -> Result<Vec<Vec<Allocation>>> { self.0.allocate_group(r) }
            fn allocate_requests(&self, l: &Location, b: usize, c: &[usize]) -> Result<Vec<Result<Vec<Allocation>>>> { self.0.allocate_requests(l, b, c) }
            fn free_group(&self, a: &[Allocation]) -> Result<()> { self.0.free_group(a) }
            fn write_replica(&self, a: &Allocation, b: &[u8]) -> Completion { self.0.write(a, b) }
            fn copy_replicas_async(self: Arc<Self>, c: Vec<(Allocation, Allocation)>) -> std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
                Box::pin(async move { self.0.copy_batch_async(&c).await })
            }
            fn free_replicas(&self, a: &[Allocation]) -> Result<()> { self.0.free_batch(a) }
            fn free_replica(&self, a: &Allocation) -> Result<()> { self.0.free_batch(std::slice::from_ref(a)) }
            fn read_replica(&self, a: &Allocation) -> Result<Vec<u8>> { self.0.read(a) }
            fn retain_allocations(&self, a: &[Allocation], i: &[usize]) -> Result<crate::memory::AllocationRetention> { self.0.retain_allocations(a, i) }
            fn pool_usage(&self, l: &Location) -> Result<crate::memory::PoolUsage> { self.0.usage(l) }
        }
        let transport: Arc<dyn Transport> = Arc::new(PoolTransport(pools.clone()));
        let store = Arc::new(ReplicaStore::new(transport));
        let key = ReplicaKey {layout: "full".into(), location: loc.clone()};
        let page = PageIdentity {parameter: "p".into(), revision: "r".into(), schema: "s".into(), component: "l0".into(), page_id: 7};
        let owner = crate::lifecycle::OwnerToken {epoch: 1, id: 1};

        let alloc1 = pools.allocate_batch(&loc, 8, 1).unwrap().remove(0);
        let alloc2 = pools.allocate_batch(&loc, 8, 1).unwrap().remove(0);
        assert!(matches!(pools.write(&alloc1, &[11u8; 8]), Completion::Complete));
        assert!(matches!(pools.write(&alloc2, &[22u8; 8]), Completion::Complete));
        let desc1 = crate::global_param::metadata::redis::PublishedReplica::from_allocation(&key, &alloc1).unwrap();
        let desc2 = crate::global_param::metadata::redis::PublishedReplica::from_allocation(&key, &alloc2).unwrap();
        let ret1 = pools.retain_allocations(std::slice::from_ref(&alloc1), &[0]).unwrap();
        let ret2 = pools.retain_allocations(std::slice::from_ref(&alloc2), &[0]).unwrap();

        store.register_staged_sources(owner, 1, vec![(page.clone(), key.clone(), alloc1.clone(), desc1.clone(), ret1)]);
        store.register_staged_sources(owner, 2, vec![(page.clone(), key.clone(), alloc2.clone(), desc2.clone(), ret2)]);
        // Both concurrent requests' distinct descriptors remain resolvable without clobbering.
        let l1 = store.acquire_staged_source(&page, &key, &desc1).expect("req 1 staged source must survive req 2 registration");
        let l2 = store.acquire_staged_source(&page, &key, &desc2).expect("req 2 staged source must resolve");
        assert_eq!(pools.read(l1.allocation()).unwrap(), vec![11u8; 8]);
        assert_eq!(pools.read(l2.allocation()).unwrap(), vec![22u8; 8]);
        drop(l1);
        assert_eq!(store.clear_staged_sources_for_request(owner, 1), 1);
        // Request 1's slot frees immediately while Request 2 remains pinned and readable.
        pools.free_batch(std::slice::from_ref(&alloc1)).unwrap();
        assert!(store.acquire_staged_source(&page, &key, &desc2).is_some());
        drop(l2);
        assert_eq!(store.clear_staged_sources_for_request(owner, 2), 1);
        pools.free_batch(std::slice::from_ref(&alloc2)).unwrap();
        assert_eq!(pools.usage(&loc).unwrap().available, 4);
    })}

    #[test]
    fn export_source_batch_falls_back_to_offloaded_local_host_tier_on_evicted_device_replica() { omni_native_runtime::task::block_on(async {
        let transport = Arc::new(crate::global_param::local_transport::LocalTransport::for_endpoint("local", 1).unwrap());
        let host_loc = Location { endpoint: "local".into(), epoch: 1, pool: "host0".into(), storage: StorageMedium::Host { numa: None, pinned: false } };
        transport.register_location(host_loc.clone(), 4, 8).unwrap();
        let store = Arc::new(ReplicaStore::new(transport));
        let metadata = crate::global_param::metadata::redis::RedisMetadata::new_local("offload-host-fallback").unwrap();
        let page = PageIdentity { parameter: "p".into(), revision: "r".into(), schema: "s".into(), component: "l0".into(), page_id: 42 };
        let host_key = ReplicaKey { layout: "full".into(), location: host_loc };
        drop(store.initialize(&page, &host_key, &[99u8; 8]).await.unwrap());
        // Simulate Decode requesting the evicted Device replica whose descriptor
        // was still cached in Redis before async directory sync flushed the move.
        let evicted_dev_key = ReplicaKey {
            layout: "full".into(),
            location: Location { endpoint: "local".into(), epoch: 1, pool: "dev0".into(), storage: StorageMedium::Device { device: 0 } }};
        let stale_dev_desc = crate::global_param::metadata::redis::PublishedReplica {
            id: "dev0-id".into(),
            provider: "local".into(),
            epoch: "1".into(),
            layout: "full".into(),
            generation: "1".into(),
            slot: "0".into(),
            bytes: "8".into(),
            state: "ready".into()};
        let leases = store
            .acquire_export_source_batch(&[(page.clone(), evicted_dev_key, stale_dev_desc)], &metadata)
            .await
            .expect("evicted Device replica must transparently fall back to identical Ready local Host replica");
        assert_eq!(leases.len(), 1);
        assert_eq!(leases[0].allocation().location.pool, "host0");
    })}

    #[test]
    fn reclaim_idle_staged_reservations_evicts_least_written_unprotected_only() {
        let transport = Arc::new(crate::global_param::local_transport::LocalTransport::for_endpoint("local", 1).unwrap());
        let loc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "gpu0".into(),
            storage: StorageMedium::Host { numa: None, pinned: false }};
        transport.register_location(loc.clone(), 6, 8).unwrap();
        let store = Arc::new(ReplicaStore::new(transport.clone()));
        let key = ReplicaKey { layout: "full".into(), location: loc.clone() };
        let page = |comp: &str, id: u64| PageIdentity {
            parameter: "p".into(),
            revision: "r".into(),
            schema: "s".into(),
            component: comp.into(),
            page_id: id};

        // Reservation A: 2 slots, 0 written (unprotected idle -> evict first)
        let res_a = Arc::new(Mutex::new(StagedIncomingReservation::new(
            store.prepare_incoming(&[(page("l0", 1), key.clone(), 8), (page("l0", 2), key.clone(), 8)]).unwrap(),
        )));
        let id_a = store.register_staged_reservation(res_a.clone());

        // Reservation B: 2 slots, 1 written (unprotected idle -> keep when A satisfies target)
        let res_b = Arc::new(Mutex::new(StagedIncomingReservation::new(
            store.prepare_incoming(&[(page("l0", 3), key.clone(), 8), (page("l0", 4), key.clone(), 8)]).unwrap(),
        )));
        res_b.lock().mark_written([(page("l0", 3), key.clone())]);
        let id_b = store.register_staged_reservation(res_b.clone());

        // Reservation C: 1 slot, in-flight wave -> never evict
        let res_c = Arc::new(Mutex::new(StagedIncomingReservation::new(
            store.prepare_incoming(&[(page("l0", 5), key.clone(), 8)]).unwrap(),
        )));
        res_c.lock().begin_wave().unwrap();
        let id_c = store.register_staged_reservation(res_c.clone());

        // Reservation D: 1 slot, protected logical page -> never evict
        let res_d = Arc::new(Mutex::new(StagedIncomingReservation::new(
            store.prepare_incoming(&[(page("l0", 6), key.clone(), 8)]).unwrap(),
        )));
        let id_d = store.register_staged_reservation(res_d.clone());
        // Keep `res_a` and `res_b` alive (simulating `PreloadWork::staged_streams`
        // holding a second `Arc` handle) and verify reclaim still releases GPU
        // slots immediately by detaching `IncomingReplicas`.
        assert_eq!(transport.pool_usage(&loc).unwrap().available, 0);

        let locs: HashSet<_> = [loc.clone()].into_iter().collect();
        let protected: HashSet<_> = [page("l0", 6).logical_key()].into_iter().collect();
        // Reclaim target_slots=2 -> drops only least-written A, frees 2 slots, preserves B/C/D.
        assert_eq!(store.reclaim_idle_staged_reservations_for_locations(&locs, &protected, 2), 1);
        assert!(!store.has_live_staged_reservation(id_a));
        assert!(store.has_live_staged_reservation(id_b));
        assert!(store.has_live_staged_reservation(id_c));
        assert!(store.has_live_staged_reservation(id_d));
        assert_eq!(transport.pool_usage(&loc).unwrap().available, 2);

        // Reclaim target_slots=4 -> drops B, still never touches in-flight C or protected D.
        assert_eq!(store.reclaim_idle_staged_reservations_for_locations(&locs, &protected, 4), 1);
        assert!(!store.has_live_staged_reservation(id_b));
        assert!(store.has_live_staged_reservation(id_c));
        assert!(store.has_live_staged_reservation(id_d));
        assert_eq!(transport.pool_usage(&loc).unwrap().available, 4);
        drop(res_a);
        drop(res_b);

        res_c.lock().end_wave();
        store.remove_staged_reservation(id_c);
        store.remove_staged_reservation(id_d);
        drop(res_c);
        drop(res_d);
        assert_eq!(transport.pool_usage(&loc).unwrap().available, 6);
    }

    #[test]
    fn restore_staged_reservation_deduplicates_arc_and_preserves_adopted_incoming() {
        let transport = Arc::new(crate::global_param::local_transport::LocalTransport::for_endpoint("local", 1).unwrap());
        let loc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "gpu0".into(),
            storage: StorageMedium::Host { numa: None, pinned: false }};
        transport.register_location(loc.clone(), 4, 8).unwrap();
        let store = Arc::new(ReplicaStore::new(transport.clone()));
        let key = ReplicaKey { layout: "full".into(), location: loc.clone() };
        let page = PageIdentity {
            parameter: "p".into(),
            revision: "r".into(),
            schema: "s".into(),
            component: "l0".into(),
            page_id: 1};
        let rows = vec![(page.clone(), key.clone(), 8)];
        let res = Arc::new(Mutex::new(StagedIncomingReservation::new(
            store.prepare_incoming(&rows).unwrap(),
        )));
        res.lock().mark_written([(page.clone(), key.clone())]);
        let id1 = store.register_staged_reservation(res.clone());
        // Restoring an already-registered reservation (e.g. during PreloadWork::cleanup
        // while staged_streams also tracked it) must NOT create a duplicate registry entry
        // whose conflict cleanup would detach `incoming` from the adopted `Arc`.
        store.restore_staged_reservation(res.clone());
        let id2 = store.register_staged_reservation(res.clone());
        assert_eq!(id1, id2);

        let adopted = store.adopt_staged_reservation_for_rows(&rows).expect("must adopt");
        assert!(adopted.lock().is_safe(), "adopted reservation must keep IncomingReplicas intact");
        let incoming = adopted.lock().take_incoming().expect("incoming must still be present for publish");
        drop(incoming);
        assert_eq!(transport.pool_usage(&loc).unwrap().available, 4);
    }

    #[test]
    fn adopt_staged_reservation_merges_multiple_disjoint_prefill_chunks() {
        let transport = Arc::new(crate::global_param::local_transport::LocalTransport::for_endpoint("local", 1).unwrap());
        let loc0 = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "l0".into(),
            storage: StorageMedium::Host { numa: None, pinned: false }};
        let loc1 = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "l1".into(),
            storage: StorageMedium::Host { numa: None, pinned: false }};
        transport.register_location(loc0.clone(), 8, 8).unwrap();
        transport.register_location(loc1.clone(), 8, 8).unwrap();
        transport.bind_aligned_group(&[loc0.clone(), loc1.clone()]).unwrap();
        let store = Arc::new(ReplicaStore::new(transport.clone()));
        let k0 = ReplicaKey { layout: "full".into(), location: loc0.clone() };
        let k1 = ReplicaKey { layout: "full".into(), location: loc1.clone() };
        let page = |comp: &str, pid: u64| PageIdentity {
            parameter: "p".into(),
            revision: "r".into(),
            schema: "s".into(),
            component: comp.into(),
            page_id: pid};
        // Simulate 3 disjoint chunked-prefill staged reservations:
        // chunk 0 (pages 1,2: all written), chunk 1 (pages 3,4: all written),
        // chunk 2 (page 5: layer 0 written, layer 1 still pending).
        let c0_rows = vec![(page("l0", 1), k0.clone(), 8), (page("l1", 1), k1.clone(), 8), (page("l0", 2), k0.clone(), 8), (page("l1", 2), k1.clone(), 8)];
        let c1_rows = vec![(page("l0", 3), k0.clone(), 8), (page("l1", 3), k1.clone(), 8), (page("l0", 4), k0.clone(), 8), (page("l1", 4), k1.clone(), 8)];
        let c2_rows = vec![(page("l0", 5), k0.clone(), 8), (page("l1", 5), k1.clone(), 8)];
        let r0 = Arc::new(Mutex::new(StagedIncomingReservation::new(store.prepare_incoming(&c0_rows).unwrap())));
        r0.lock().mark_written(c0_rows.iter().map(|(p, k, _)| (p.clone(), k.clone())));
        let r1 = Arc::new(Mutex::new(StagedIncomingReservation::new(store.prepare_incoming(&c1_rows).unwrap())));
        r1.lock().mark_written(c1_rows.iter().map(|(p, k, _)| (p.clone(), k.clone())));
        let r2 = Arc::new(Mutex::new(StagedIncomingReservation::new(store.prepare_incoming(&c2_rows).unwrap())));
        r2.lock().mark_written([(page("l0", 5), k0.clone())]);
        let id0 = store.register_staged_reservation(r0.clone());
        let id1 = store.register_staged_reservation(r1.clone());
        let id2 = store.register_staged_reservation(r2.clone());

        let mut full_rows = Vec::new();
        full_rows.extend(c0_rows.clone());
        full_rows.extend(c1_rows.clone());
        full_rows.extend(c2_rows.clone());
        // Add 1 trailing seam page (page 6) not covered by any staged chunk.
        full_rows.push((page("l0", 6), k0.clone(), 8));
        full_rows.push((page("l1", 6), k1.clone(), 8));

        let adopted = store.adopt_staged_reservation_for_rows(&full_rows).expect("must merge all 3 chunks");
        assert!(!store.has_live_staged_reservation(id0));
        assert!(!store.has_live_staged_reservation(id1));
        assert!(!store.has_live_staged_reservation(id2));
        {
            let guard = adopted.lock();
            assert!(guard.is_safe());
            assert_eq!(guard.written_count(), 9, "all 9 already-written rows across 3 chunks must be preserved");
            let rem = guard.unwritten_targets();
            assert_eq!(rem.len(), 1, "only the 1 unwritten layer on page 5 remains");
            assert_eq!(rem[0].0, page("l1", 5));
            let extra: Vec<_> = full_rows.iter().filter(|(p, k, _)| !guard.contains_target(p, k)).collect();
            assert_eq!(extra.len(), 2, "only trailing page 6 (2 layers) should be extra_rows");
        }
        let inc = adopted.lock().take_incoming().expect("merged incoming present");
        drop(inc);
        assert_eq!(transport.pool_usage(&loc0).unwrap().available, 8);
        assert_eq!(transport.pool_usage(&loc1).unwrap().available, 8);
    }

    #[test]
    fn partial_aligned_group_macro_incoming_never_publishes_subset_and_mirror_mount_publishes_full_group() {
        omni_native_runtime::task::block_on(async {
            use crate::global_param::local_transport::LocalTransport;
            #[derive(Default)]
            struct BatchRecorder {
                batches: Mutex<Vec<Vec<(u64, String)>>>,
            }
            #[async_trait::async_trait]
            impl ReplicaMetadata for BatchRecorder {
                async fn publish(&self, page: &PageIdentity, key: &ReplicaKey, _: &Allocation) -> Result<()> {
                    self.batches.lock().push(vec![(page.page_id, key.location.pool.clone())]);
                    Ok(())
                }
                async fn withdraw(&self, _: &PageIdentity, _: &ReplicaKey, _: &Allocation) -> Result<()> { Ok(()) }
                async fn publish_batch(&self, rows: &[(PageIdentity, ReplicaKey, Allocation)]) -> Result<()> {
                    self.batches
                        .lock()
                        .push(rows.iter().map(|(p, k, _)| (p.page_id, k.location.pool.clone())).collect());
                    Ok(())
                }
                async fn publish_requests(&self, requests: &[crate::global_param::metadata::Publication]) -> Result<Vec<Result<()>>> {
                    let mut flat = Vec::new();
                    for req in requests {
                        for (p, k, _) in &req.pages {
                            flat.push((p.page_id, k.location.pool.clone()));
                        }
                    }
                    if !flat.is_empty() {
                        self.batches.lock().push(flat);
                    }
                    Ok(requests.iter().map(|_| Ok(())).collect())
                }
                async fn publish_views(&self, views: &[crate::global_param::metadata::PublicationView<'_>]) -> Result<Vec<Result<()>>> {
                    let mut flat = Vec::new();
                    for view in views {
                        for (p, k, _) in &view.pages {
                            flat.push((p.page_id, k.location.pool.clone()));
                        }
                    }
                    if !flat.is_empty() {
                        self.batches.lock().push(flat);
                    }
                    Ok(views.iter().map(|_| Ok(())).collect())
                }
                async fn withdraw_batch(&self, _: &[(PageIdentity, ReplicaKey, Allocation)]) -> Result<()> { Ok(()) }
            }

            let transport = Arc::new(LocalTransport::default());
            let k0 = ReplicaKey {
                layout: "full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "host_k".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let k1 = ReplicaKey {
                layout: "full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "host_v".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            transport.register_location(k0.location.clone(), 8, 8).unwrap();
            transport.register_location(k1.location.clone(), 8, 8).unwrap();
            transport
                .bind_aligned_group(&[k0.location.clone(), k1.location.clone()])
                .unwrap();
            let recorder = Arc::new(BatchRecorder::default());
            let store = Arc::new(ReplicaStore::with_metadata(transport.clone(), Some(recorder.clone())));
            store.set_macro_page_policy(super::super::macro_page::MacroPagePolicy::with_macro_pages(4).unwrap());
            let mk = |comp: &str, pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: comp.into(),
                page_id: pid,
            };
            let ns = super::super::macro_page::MacroNamespace::from_page(&mk("k", 4));
            store.macro_directory().register_full_block_template(&ns, 4, vec![1, 2, 3, 4], 0);

            // Install fine pages [1, 2, 3] on aligned (host_k, host_v).
            for pid in 1u64..=3 {
                let mut inc = store
                    .prepare_incoming(&[(mk("k", pid), k0.clone(), 8), (mk("v", pid), k1.clone(), 8)])
                    .unwrap();
                let allocs: Vec<_> = inc.targets().map(|(_, _, a)| a.clone()).collect();
                for alloc in &allocs {
                    assert!(matches!(transport.write_replica(alloc, &[pid as u8; 8]), Completion::Complete));
                }
                inc.fenced();
                inc.publish().await.unwrap();
            }
            // Mark page 1 on host_v transiently Removing so host_k sees all [1..=4] Ready while
            // host_v does not (reproducing partial aligned readiness during concurrent transition).
            {
                let h = store.page(&mk("v", 1), false).unwrap();
                let mut guard = h.lock();
                guard.replicas.get_mut(&k1).unwrap().set_phase(ReplicaPhase::Removing);
            }
            // Now receive boundary page 4 on BOTH host_k and host_v: host_k has [1..=4], host_v only has [4].
            // IncomingReplicas::publish must NOT publish a partial subset (1/2) for host_k alone!
            let mut inc4 = store
                .prepare_incoming(&[(mk("k", 4), k0.clone(), 8), (mk("v", 4), k1.clone(), 8)])
                .unwrap();
            let allocs: Vec<_> = inc4.targets().map(|(_, _, a)| a.clone()).collect();
            for a in &allocs {
                assert!(matches!(transport.write_replica(a, &[4u8; 8]), Completion::Complete));
            }
            inc4.fenced();
            inc4.publish().await.unwrap();
            assert!(
                recorder.batches.lock().is_empty(),
                "partial aligned macro boundary must never publish subset into legacy :page: keys: {:?}",
                *recorder.batches.lock()
            );

            // Settle page 1 on host_v back to Ready; mirror-mount must now publish BOTH host_k
            // and host_v of boundary page 4 atomically in one single batch.
            {
                let h = store.page(&mk("v", 1), false).unwrap();
                let mut guard = h.lock();
                guard.replicas.get_mut(&k1).unwrap().set_phase(ReplicaPhase::Ready);
            }
            store
                .try_mirror_mount_and_publish_for_pages(&[(mk("k", 4), k0.clone()), (mk("v", 4), k1.clone())])
                .await;
            let batches = recorder.batches.lock().clone();
            assert_eq!(batches.len(), 1, "expected exactly one atomic aligned-group publication: {batches:?}");
            let mut batch = batches[0].clone();
            batch.sort();
            assert_eq!(batch, vec![(4, "host_k".into()), (4, "host_v".into())]);
        });
    }

    #[test]
    fn prepare_incoming_preserves_first_seen_page_order_for_aligned_components() {
        let transport = Arc::new(crate::global_param::local_transport::LocalTransport::default());
        let host_k = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "order_k".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        let host_v = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "order_v".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        transport.register_location(host_k.clone(), 8, 8).unwrap();
        transport.register_location(host_v.clone(), 8, 8).unwrap();
        transport
            .bind_aligned_group(&[host_k.clone(), host_v.clone()])
            .unwrap();
        let store = Arc::new(ReplicaStore::new(transport));
        let key_k = ReplicaKey { location: host_k, layout: "l".into() };
        let key_v = ReplicaKey { location: host_v, layout: "l".into() };
        let make = |comp: &str, pid: u64| PageIdentity {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s".into(),
            component: comp.into(),
            page_id: pid,
        };
        let rows = vec![
            (make("k", 900), key_k.clone(), 8),
            (make("k", 100), key_k.clone(), 8),
            (make("k", 500), key_k.clone(), 8),
            (make("v", 500), key_v.clone(), 8),
            (make("v", 900), key_v.clone(), 8),
            (make("v", 100), key_v.clone(), 8),
        ];
        let incoming = store.prepare_incoming(&rows).unwrap();
        let mut slots_by_comp: HashMap<(&str, u64), u32> = HashMap::new();
        for (page, _, alloc) in incoming.targets() {
            slots_by_comp.insert((page.component.as_ref(), page.page_id), alloc.slot);
        }
        assert_eq!(slots_by_comp[&("k", 900)], 0);
        assert_eq!(slots_by_comp[&("k", 100)], 1);
        assert_eq!(slots_by_comp[&("k", 500)], 2);
        assert_eq!(slots_by_comp[&("v", 900)], 0);
        assert_eq!(slots_by_comp[&("v", 100)], 1);
        assert_eq!(slots_by_comp[&("v", 500)], 2);
    }

    #[test]
    fn zero_clone_prepare_incoming_and_publish_parity_with_oom_rollback_and_mark_handles_changed() {
        omni_native_runtime::task::block_on(async {
            use crate::global_param::local_transport::LocalTransport;
            use crate::global_param::metadata::{Publication, PublicationRefView, PublicationView, ReplicaMetadata};
            use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

            struct RecordingOomMetadata {
                fail_second_batch: AtomicBool,
                published_batches: Mutex<Vec<Vec<(PageIdentity, ReplicaKey)>>>,
                withdrawn_rows: Mutex<Vec<(PageIdentity, ReplicaKey)>>,
                ref_view_calls: AtomicUsize,
            }
            #[async_trait::async_trait]
            impl ReplicaMetadata for RecordingOomMetadata {
                async fn publish(&self, _: &PageIdentity, _: &ReplicaKey, _: &Allocation) -> Result<()> { Ok(()) }
                async fn withdraw(&self, _: &PageIdentity, _: &ReplicaKey, _: &Allocation) -> Result<()> { Ok(()) }
                async fn withdraw_batch(&self, items: &[(PageIdentity, ReplicaKey, Allocation)]) -> Result<()> {
                    let mut guard = self.withdrawn_rows.lock();
                    for (p, k, _) in items {
                        guard.push((p.clone(), k.clone()));
                    }
                    Ok(())
                }
                async fn publish_batch(&self, _: &[(PageIdentity, ReplicaKey, Allocation)]) -> Result<()> { Ok(()) }
                async fn publish_requests(&self, requests: &[Publication]) -> Result<Vec<Result<()>>> {
                    let views: Vec<_> = requests.iter().map(PublicationView::from).collect();
                    self.publish_views(&views).await
                }
                async fn publish_ref_views(&self, requests: &[PublicationRefView<'_>]) -> Result<Vec<Result<()>>> {
                    self.ref_view_calls.fetch_add(1, Ordering::SeqCst);
                    let mut out = Vec::with_capacity(requests.len());
                    for (idx, req) in requests.iter().enumerate() {
                        if self.fail_second_batch.load(Ordering::Acquire) && idx == 1 {
                            out.push(Err(DataFlowError::Metadata(
                                "OOM command not allowed when used memory > maxmemory".into(),
                            )));
                        } else {
                            self.published_batches.lock().push(
                                req.pages.iter().map(|&(p, k, _)| (p.clone(), k.clone())).collect(),
                            );
                            out.push(Ok(()));
                        }
                    }
                    Ok(out)
                }
            }

            let transport = Arc::new(LocalTransport::for_endpoint("local", 1).unwrap());
            let loc_k = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "pub_k".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            let loc_v = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "pub_v".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            transport.register_location(loc_k.clone(), 400, 8).unwrap();
            transport.register_location(loc_v.clone(), 400, 8).unwrap();
            transport.bind_aligned_group(&[loc_k.clone(), loc_v.clone()]).unwrap();

            let meta = Arc::new(RecordingOomMetadata {
                fail_second_batch: AtomicBool::new(false),
                published_batches: Mutex::new(Vec::new()),
                withdrawn_rows: Mutex::new(Vec::new()),
                ref_view_calls: AtomicUsize::new(0),
            });
            let store = Arc::new(ReplicaStore::with_metadata(transport.clone(), Some(meta.clone())));
            let key_k = ReplicaKey { location: loc_k.clone(), layout: "tp1".into() };
            let key_v = ReplicaKey { location: loc_v.clone(), layout: "tp1".into() };
            let mk_page = |comp: &str, pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: Arc::from(comp),
                page_id: pid,
            };

            // Part A: 150 logical pages x 2 components = 300 rows (> 256 batch boundary) with !macro_enabled
            let mut rows = Vec::with_capacity(300);
            for pid in 0..150u64 {
                rows.push((mk_page("k", pid), key_k.clone(), 8));
                rows.push((mk_page("v", pid), key_v.clone(), 8));
            }
            let mut incoming = store.prepare_incoming(&rows).unwrap();
            assert_eq!(incoming.items.len(), 300);
            // Verify shared Arc<ReplicaKey> deduplication across items in the same pool.
            let first_k = incoming.items.iter().find(|i| i.handle.identity.component.as_ref() == "k").unwrap();
            for item in incoming.items.iter().filter(|i| i.handle.identity.component.as_ref() == "k") {
                assert!(Arc::ptr_eq(&first_k.key, &item.key));
            }
            // Verify mark_handles_changed notifies capacity waiters directly without PageDirectory scan.
            let events = store.capacity_events().expect("local transport exposes CapacityEvents");
            let obs_before = events.observe();
            incoming.mark_handles_changed();
            assert!(events.observe() > obs_before, "mark_handles_changed must advance capacity event revision");

            incoming.arm();
            incoming.fenced();
            incoming.publish().await.unwrap();
            assert_eq!(meta.ref_view_calls.load(Ordering::SeqCst), 1);
            let batches = meta.published_batches.lock().clone();
            assert_eq!(batches.len(), 2, "300 rows must partition into 256 + 44 publication views");
            assert_eq!(batches[0].len(), 256);
            assert_eq!(batches[1].len(), 44);
            for item in &incoming.items {
                let page = item.handle.lock();
                assert!(page.replicas[item.key.as_ref()].metadata_published);
            }
            drop(incoming);

            // Part B: OOM rollback on chunk 2 of 2 withdraws chunk 1 cleanly and returns Exhausted.
            meta.published_batches.lock().clear();
            meta.withdrawn_rows.lock().clear();
            meta.fail_second_batch.store(true, Ordering::Release);
            let mut oom_rows = Vec::with_capacity(300);
            for pid in 200..350u64 {
                oom_rows.push((mk_page("k", pid), key_k.clone(), 8));
                oom_rows.push((mk_page("v", pid), key_v.clone(), 8));
            }
            let mut oom_incoming = store.prepare_incoming(&oom_rows).unwrap();
            oom_incoming.arm();
            oom_incoming.fenced();
            let err = oom_incoming.publish().await.expect_err("OOM on chunk 2 must fail with Exhausted");
            assert!(matches!(err, DataFlowError::Exhausted(_)), "expected Exhausted, got {err:?}");
            assert!(!oom_incoming.publication_started);
            assert!(oom_incoming.safe);
            assert_eq!(
                meta.withdrawn_rows.lock().len(),
                256,
                "first committed chunk (256 rows) must be rolled back via withdraw_batch"
            );
            drop(oom_incoming);
        });
    }
}
