//! Logical Macro-Page Directory & Lifecycle Index for `ReplicaStore`.
//!
//! Physical allocation and engine IO remain fine-grained (`L1Block(P)` of 64/128
//! tokens) with zero internal fragmentation. This module layers a purely
//! content-addressed logical macro-page index on top of fine-page replicas:
//! - **Publication**: When a sequence produces complete logical macro blocks of
//!   `K = macro_pages` fine pages (`macro_page_tokens / page_size`), ONLY the
//!   boundary fine page (`macro_page_id = fine_page_ids[K - 1]`) is announced to
//!   Redis `:gb:`/`:gpage:` (cutting Redis metadata entries and write OPS by
//!   `K`x, e.g. 64x-128x at 8K tokens). Sub-macro tails (`< K` fine pages) stay
//!   resident in local cache without publishing to Redis.
//! - **Fine-Page Mounting & Shared-Prefix Reference Counting**: Each registered
//!   macro block mounts its `K` constituent fine pages and increments each fine
//!   page's per-location `macro_refcount`. Overlapping prefixes (e.g. shared 2K
//!   system prompt across two 8K macro blocks) share the exact same physical
//!   fine slots and remain protected as long as ANY surviving macro block
//!   references them.
//! - **Macro-Atomic Eviction**: Evicting a macro block withdraws its single
//!   Redis `macro_page_id` first, decrements `macro_refcount` on its `K` fine
//!   pages, and physically frees strictly those fine pages whose `macro_refcount`
//!   reached `0` (and have no active readers/session protection). Unmounted
//!   sub-macro fine pages (`macro_refcount == 0`) evict directly locally with
//!   ZERO Redis withdrawals.
//! - **DP Master & Multi-Rank DCP/PP**: When a DP domain spans multiple ranks
//!   (e.g. `PageStripe` DCP or multi-stage PP), each rank tracks its local
//!   stripe subset under the SAME `macro_page_id` (the global block boundary's
//!   chained `page_id`), while DP Master (`dp_master_publish`) owns the single
//!   Redis publication/withdrawal under the domain's topology descriptor.

use crate::memory::{Location, StorageMedium};
use crate::types::{DataFlowError, Result};
use parking_lot::RwLock;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use super::{PageIdentity, ReplicaKey};

/// Configurable logical macro-page policy.
///
/// - `macro_pages == 0` (or `1`): fine-page Redis publication mode (legacy).
/// - `macro_pages > 1`: logical macro-page mode (e.g. `macro_page_tokens=8192`
///   with `page_size=64` => `macro_pages=128`; with `page_size=128` => `64`).
///   Only complete blocks of `macro_pages` fine pages publish to Redis; sub-macro
///   sequences (`< macro_pages`) stay purely local (served via session routing
///   and direct PD preload).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MacroPagePolicy {
    /// Number of fine pages per logical macro page (`0` or `1` disables macro folding).
    pub macro_pages: usize,
    /// Optional token-level macro size (used when computing `macro_pages` from
    /// a runtime `page_size` if `macro_pages` is not directly set).
    pub macro_page_tokens: usize,
}

impl Default for MacroPagePolicy {
    fn default() -> Self {
        Self {
            macro_pages: 0,
            macro_page_tokens: 0,
        }
    }
}

impl MacroPagePolicy {
    pub const MAX_MACRO_PAGES: usize = 65_536;
    pub const MAX_MACRO_TOKENS: usize = 1_048_576;

    /// Load policy from environment (`OMNI_FLOW_REDIS_MACRO_PAGE_COUNT` or
    /// `OMNI_FLOW_REDIS_MACRO_PAGE_TOKENS`). Defaults to disabled (`0`) so
    /// existing fine-page unit tests keep exact compatibility unless opted in.
    pub fn from_env() -> Self {
        let mut policy = Self::default();
        if let Ok(raw) = std::env::var("OMNI_FLOW_REDIS_MACRO_PAGE_COUNT") {
            if let Ok(parsed) = raw.trim().parse::<usize>() {
                if parsed <= Self::MAX_MACRO_PAGES {
                    policy.macro_pages = parsed;
                }
            }
        }
        if let Ok(raw) = std::env::var("OMNI_FLOW_REDIS_MACRO_PAGE_TOKENS") {
            if let Ok(parsed) = raw.trim().parse::<usize>() {
                if parsed <= Self::MAX_MACRO_TOKENS {
                    policy.macro_page_tokens = parsed;
                }
            }
        }
        policy
    }

    pub fn with_macro_pages(macro_pages: usize) -> Result<Self> {
        if macro_pages > Self::MAX_MACRO_PAGES {
            return Err(DataFlowError::Invalid("macro_pages exceeds maximum bound".into()));
        }
        Ok(Self {
            macro_pages,
            macro_page_tokens: 0,
        })
    }

    pub fn with_tokens_and_page_size(macro_page_tokens: usize, page_size: usize) -> Result<Self> {
        if macro_page_tokens == 0 {
            return Ok(Self::default());
        }
        if page_size == 0 || macro_page_tokens > Self::MAX_MACRO_TOKENS || macro_page_tokens % page_size != 0 {
            return Err(DataFlowError::Invalid(format!(
                "macro_page_tokens ({macro_page_tokens}) must be a positive multiple of page_size ({page_size})"
            )));
        }
        let macro_pages = macro_page_tokens / page_size;
        if macro_pages > Self::MAX_MACRO_PAGES {
            return Err(DataFlowError::Invalid("derived macro_pages exceeds maximum bound".into()));
        }
        Ok(Self {
            macro_pages,
            macro_page_tokens,
        })
    }

    /// Effective fine-page count per macro block (`1` means fine-page mode).
    #[inline]
    pub fn effective_pages(&self, fine_page_tokens: Option<usize>) -> usize {
        if self.macro_pages > 1 {
            return self.macro_pages;
        }
        if self.macro_page_tokens > 0 {
            if let Some(ps) = fine_page_tokens.filter(|&ps| ps > 0) {
                if self.macro_page_tokens % ps == 0 {
                    return (self.macro_page_tokens / ps).max(1);
                }
            }
        }
        1
    }

    #[inline]
    pub fn enabled(&self) -> bool {
        self.macro_pages > 1 || self.macro_page_tokens > 0
    }
}

/// Canonical logical resource namespace `(parameter, revision, schema)` isolating
/// macro templates, boundaries, and checkpoint bindings across co-located models.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct MacroNamespace {
    pub parameter: Arc<str>,
    pub revision: Arc<str>,
    pub schema: Arc<str>,
}

impl MacroNamespace {
    #[inline]
    pub fn new(parameter: Arc<str>, revision: Arc<str>, schema: Arc<str>) -> Self {
        Self {
            parameter,
            revision,
            schema,
        }
    }

    #[inline]
    pub fn from_page(page: &PageIdentity) -> Self {
        Self {
            parameter: page.parameter.clone(),
            revision: page.revision.clone(),
            schema: page.schema.clone(),
        }
    }
}

/// Canonical resource + storage tier scope for a mounted macro page.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct MacroScope {
    pub parameter: Arc<str>,
    pub revision: Arc<str>,
    pub schema: Arc<str>,
    pub anchor_location: Location,
}

impl MacroScope {
    #[inline]
    pub fn namespace(&self) -> MacroNamespace {
        MacroNamespace {
            parameter: self.parameter.clone(),
            revision: self.revision.clone(),
            schema: self.schema.clone(),
        }
    }
}

/// Key uniquely identifying one mounted logical macro block on one physical
/// aligned-pool group (tier/DP replica).
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct MacroBlockKey {
    pub scope: MacroScope,
    /// Boundary fine page's chained `page_id` (`fine_page_ids.last()`).
    pub macro_page_id: u64,
}

/// One mounted logical macro page on a local aligned-pool group.
#[derive(Clone, Debug)]
pub struct MacroBlockEntry {
    pub key: MacroBlockKey,
    /// Ordered fine `page_id`s mounted under this macro block on this MM
    /// (for non-striped DP: all `K` fine pages; for DCP `PageStripe`: the
    /// local stripe's `K / stride` fine pages).
    pub fine_page_ids: Vec<u64>,
    /// Anchor component & replica key used to drive aligned withdrawal & free.
    pub anchor_component: Arc<str>,
    pub anchor_key: ReplicaKey,
    /// Logical macro block index (`0, 1, 2, ...`, used for tail-to-head ordering
    /// on equal recency).
    pub macro_index: u32,
    /// Monotonic local incarnation generation published to Redis for this macro block.
    pub macro_generation: u64,
    /// Whether this macro block is currently published in Redis `:gb:`/`:gpage:`.
    pub published: bool,
    /// Whether this entry incremented `boundary_index` on mount (false for
    /// non-boundary DCP stripes so unmount never underflows sibling counts).
    pub boundary_registered: bool,
    /// True iff this block covers all `K` full fine pages (`fine_page_ids.len() == K`
    /// with zero partial tail) and is eligible for Redis `:gb:` publication and
    /// macro fast-path matching. False for unified local sub-macro / partial-page
    /// tail blocks (`published == false`, zero padding, zero Redis writes).
    pub is_complete: bool,
    /// Exact valid token count inside this block (`0` if page token granularity
    /// was unspecified; otherwise `full_fine_pages * page_size + partial_tail_tokens`).
    pub valid_tokens: u32,
    /// Last access timestamp for macro-level LRU ordering.
    pub touched: Instant,
    /// Decaying reuse hit counter for scan-resistant frequency-tiered eviction
    /// (matching `ReclaimIndex`'s `(frequency_tier, touched)` policy so one-shot
    /// cold scans never evict hot shared-prefix macro blocks).
    pub hit_count: u16,
    /// Directory access epoch when `hit_count` was last updated.
    pub hit_epoch: u64,
    /// Frequency tier currently indexed inside `evict_index` for exact `O(log M)` updates/removals.
    pub(crate) indexed_tier: u8,
    /// Storage medium of the anchor pool.
    pub storage: StorageMedium,
    /// Single combined Linear/SWA boundary checkpoint small-page(s) mounted on
    /// this macro block (`end == (macro_index + 1) * macro_page_tokens`).
    /// Protected from independent eviction while this macro block lives, and
    /// co-evicted atomically when its last referencing macro block is evicted.
    pub attached_checkpoints: Vec<(PageIdentity, ReplicaKey)>,
}

impl MacroBlockEntry {
    /// Decayed reuse frequency tier at `current_epoch`:
    /// `0` = never hit since mount (one-shot scan), `1` = 1–2 hits,
    /// `2` = 3–7 hits, `3` = 8+ hits.
    #[inline]
    pub fn frequency_tier(&self, current_epoch: u64) -> u8 {
        let shift = current_epoch.saturating_sub(self.hit_epoch).min(15) as u32;
        let decayed = self.hit_count.checked_shr(shift).unwrap_or(0);
        match decayed {
            0 => 0,
            1..=2 => 1,
            3..=7 => 2,
            _ => 3,
        }
    }

    #[inline]
    fn record_hit(&mut self, current_epoch: u64) {
        let shift = current_epoch.saturating_sub(self.hit_epoch).min(15) as u32;
        let decayed = self.hit_count.checked_shr(shift).unwrap_or(0);
        self.hit_count = decayed.saturating_add(1);
        self.hit_epoch = current_epoch;
    }
}

/// Outcome of mounting a macro block in `MacroDirectory`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MountOutcome {
    /// Newly mounted (caller should publish `macro_page_id` to Redis if owner).
    MountedNew { macro_generation: u64 },
    /// Already mounted identically (refreshed `touched`, no duplicate Redis publish).
    AlreadyMounted { macro_generation: u64 },
}

/// Outcome of detaching/unmounting a macro block during eviction.
#[derive(Clone, Debug)]
pub struct UnmountResult {
    pub entry: MacroBlockEntry,
    /// Subset of `entry.fine_page_ids` whose `macro_refcount` dropped to `0`
    /// on this `MacroScope` and are now eligible for physical reclamation.
    /// Shared prefix fine pages still mounted by another live macro block are
    /// EXCLUDED so eviction never punches holes in sibling macro blocks!
    pub releasable_fine_page_ids: Vec<u64>,
    /// Subset of `entry.attached_checkpoints` whose `checkpoint_refcount` dropped
    /// to `0` and should be co-evicted alongside this macro block.
    pub releasable_checkpoints: Vec<(PageIdentity, ReplicaKey)>,
}

/// Pre-flight plan produced while the macro block remains mounted and marked
/// `evicting` so concurrent fine reclaim cannot reclaim constituent pages
/// across async Redis withdrawal.
#[derive(Clone, Debug)]
pub struct PendingMacroEvict {
    pub entry: MacroBlockEntry,
    pub releasable_fine_page_ids: Vec<u64>,
    pub releasable_checkpoints: Vec<(PageIdentity, ReplicaKey)>,
    /// Sibling mounted macro blocks on the same MM/resource/storage sharing
    /// `macro_page_id` with `published == true` (e.g. boundary DCP stripe when
    /// a non-boundary stripe is evicted first).
    pub published_siblings: Vec<MacroBlockEntry>,
}

/// Local MM-side index tracking logical macro pages -> mounted fine pages and
/// reverse fine-page -> parent macro blocks reference counts.
#[derive(Default)]
pub struct MacroDirectory {
    state: RwLock<MacroDirectoryState>,
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
struct PendingStripeAssemblyKey {
    namespace: MacroNamespace,
    correlation: String,
    layout: String,
    storage_class: u8,
    stride: u32,
}

#[derive(Clone, Debug)]
pub struct AssembledLocalStripe {
    pub first: u32,
    pub anchor_component: Arc<str>,
    pub anchor_key: ReplicaKey,
    pub sequence: Vec<u64>,
}

fn storage_class_tag(storage: &StorageMedium) -> u8 {
    match storage {
        StorageMedium::Device { .. } => 0,
        StorageMedium::Host { .. } => 1,
        StorageMedium::File { .. } => 2,
    }
}

/// Compact set of parent `u64` macro IDs keeping the 99% single-parent case
/// inline with zero heap allocation (16 bytes vs ~160 bytes for `HashSet<u64>`).
#[derive(Clone, Debug)]
enum CompactU64Set {
    One(u64),
    Many(Box<HashSet<u64, ahash::RandomState>>),
}

impl CompactU64Set {
    #[inline]
    fn insert(&mut self, value: u64) {
        match self {
            Self::One(existing) => {
                if *existing != value {
                    let mut set = HashSet::with_capacity_and_hasher(2, ahash::RandomState::default());
                    set.insert(*existing);
                    set.insert(value);
                    *self = Self::Many(Box::new(set));
                }
            }
            Self::Many(set) => {
                set.insert(value);
            }
        }
    }

    /// Remove `value`; returns `true` iff the set is now empty and should be removed.
    #[inline]
    fn remove_became_empty(&mut self, value: u64) -> bool {
        match self {
            Self::One(existing) => *existing == value,
            Self::Many(set) => {
                set.remove(&value);
                if set.is_empty() {
                    true
                } else if set.len() == 1 {
                    let only = *set.iter().next().unwrap();
                    *self = Self::One(only);
                    false
                } else {
                    false
                }
            }
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::One(_) => 1,
            Self::Many(set) => set.len(),
        }
    }

    #[inline]
    fn is_solo(&self, macro_page_id: u64) -> bool {
        match self {
            Self::One(existing) => *existing == macro_page_id,
            Self::Many(set) => set.len() <= 1 && set.contains(&macro_page_id),
        }
    }

    #[inline]
    fn for_each(&self, mut f: impl FnMut(u64)) {
        match self {
            Self::One(v) => f(*v),
            Self::Many(set) => {
                for &v in set.iter() {
                    f(v);
                }
            }
        }
    }

    #[inline]
    fn any(&self, mut pred: impl FnMut(u64) -> bool) -> bool {
        match self {
            Self::One(v) => pred(*v),
            Self::Many(set) => set.iter().any(|&v| pred(v)),
        }
    }

    #[inline]
    fn to_vec(&self) -> Vec<u64> {
        match self {
            Self::One(v) => vec![*v],
            Self::Many(set) => set.iter().copied().collect(),
        }
    }
}

type ScopedFineMap<K> = HashMap<K, HashMap<u64, CompactU64Set, ahash::RandomState>, ahash::RandomState>;

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct MacroEvictOrderKey {
    tier: u8,
    touched: Instant,
    rev_macro_index: std::cmp::Reverse<u32>,
    macro_page_id: u64,
    scope: MacroScope,
}

#[derive(Default)]
struct LocationEvictIndex {
    epoch: u64,
    order: std::collections::BTreeSet<MacroEvictOrderKey>,
}

#[derive(Default)]
struct MacroDirectoryState {
    next_generation: u64,
    /// Monotonic clock for LRU ordering of inactive `full_block_templates` and
    /// pre-mount `macro_checkpoints`.
    template_clock: u64,
    /// Monotonic macro-block reuse counter driving frequency-tier epoch decay.
    accesses: u64,
    /// `MacroBlockKey -> MacroBlockEntry`.
    blocks: HashMap<MacroBlockKey, MacroBlockEntry, ahash::RandomState>,
    /// Per-`anchor_location` ordered eviction index (`(tier, touched, Reverse<macro_index>, macro_page_id, scope)`),
    /// enabling `O(k log M)` bounded candidate selection and `O(1)` oldest-block peeking without full-map clones.
    evict_index: HashMap<Location, LocationEvictIndex, ahash::RandomState>,
    /// Secondary index `(MacroNamespace, macro_page_id) -> mounted MacroBlockKeys`,
    /// eliminating `O(M)` scans in `unmount_block`, `attach_boundary_checkpoint`,
    /// `sibling_striped_macro_scopes`, and `begin_evict_block`.
    ns_boundary_blocks: HashMap<(MacroNamespace, u64), Vec<MacroBlockKey>, ahash::RandomState>,
    /// Secondary index `checkpoint_location -> mounted MacroBlockKeys` referencing that
    /// checkpoint pool location, avoiding full `blocks` scans under checkpoint pressure.
    checkpoint_location_blocks: HashMap<Location, HashSet<MacroBlockKey, ahash::RandomState>, ahash::RandomState>,
    /// Reverse index: `MacroScope -> (fine_page_id -> compact set of mounted macro_page_ids)`.
    /// Nested by scope so `MacroScope` is stored once per pool group instead of per fine page.
    fine_to_macros: ScopedFineMap<MacroScope>,
    /// Per-component registered fine-page token size (`> 0` for dense `token_pages`
    /// KV components eligible for macro-page folding; `0` explicitly marks non-macro
    /// components such as linear `state_slots`, SWA `window_pages`, or checkpoints).
    component_page_tokens: HashMap<(Arc<str>, Arc<str>, Arc<str>, Arc<str>), usize, ahash::RandomState>,
    /// Per-target cyclic `PageStripe` registered by striped distributed layouts
    /// (e.g., DCP / KVP where rank `r` owns global fine pages `k % stride == r`).
    target_page_stripes: HashMap<ReplicaKey, crate::service::models::PageStripe, ahash::RandomState>,
    /// Per-target `ComponentTokenShard` registered from `ComponentParallelDomain`
    /// (e.g. `Cyclic { stride, first, interleave_size }` under DCP). Only non-`Full`
    /// entries are stored so non-DCP workloads incur zero lookup overhead.
    target_token_shards: HashMap<ReplicaKey, crate::service::models::ComponentTokenShard, ahash::RandomState>,
    /// Targets explicitly marked `publish_owner = false` by `ComponentParallelDomain`
    /// (redundant KVP/CP replicas under `rank0_only` policy): adopted locally
    /// for warm hits while skipping duplicate Redis directory announcements.
    non_publish_owner_targets: HashSet<ReplicaKey, ahash::RandomState>,
    /// Reverse index for mounted macro-boundary Linear/SWA checkpoint small-pages:
    /// `(PageIdentity, ReplicaKey) -> set of parent MacroBlockKeys`.
    checkpoint_to_macros: HashMap<(PageIdentity, ReplicaKey), HashSet<MacroBlockKey, ahash::RandomState>, ahash::RandomState>,
    /// Persistent boundary checkpoint index `((namespace, macro_page_id) -> (checkpoints, lru_seq))`
    /// retained while any tier mounts `(namespace, macro_page_id)` (or until its first
    /// mount arrives) so later tier mirror-mounts (e.g. Device -> Host) inherit the
    /// checkpoint refcount and Device eviction never deletes a checkpoint still
    /// required by Host. Live mounted entries are never evicted.
    macro_checkpoints: HashMap<(MacroNamespace, u64), (Vec<(PageIdentity, ReplicaKey)>, u64), ahash::RandomState>,
    /// FIFO/LRU queue of `(seq, (namespace, macro_page_id))` for amortized `O(1)` inactive checkpoint eviction.
    checkpoint_lru: std::collections::VecDeque<(u64, (MacroNamespace, u64))>,
    /// Namespaces that have registered/attached boundary checkpoints (Linear/SWA)
    /// so prefix cost cutoffs align automatically to macro checkpoint boundaries.
    namespaces_with_checkpoints: HashSet<MacroNamespace, ahash::RandomState>,
    /// O(1) index of active mounted macro boundary `(namespace, page_id)` ->
    /// `(refcount, fine_page_ids, macro_index)` so tiering copies and incoming
    /// receives publish ONLY macro boundary pages to Redis and mirror-mount them.
    boundary_index: HashMap<(MacroNamespace, u64), (usize, Vec<u64>, u32), ahash::RandomState>,
    /// Full `K`-page global templates for mounted/discovered macro blocks keyed by
    /// `(namespace, macro_page_id)` with LRU sequence for inactive-only eviction.
    full_block_templates: HashMap<(MacroNamespace, u64), (Vec<u64>, u32, u64), ahash::RandomState>,
    /// FIFO/LRU queue of `(seq, (namespace, macro_page_id))` for amortized `O(1)` inactive template eviction.
    template_lru: std::collections::VecDeque<(u64, (MacroNamespace, u64))>,
    /// Reverse index: `namespace -> (fine_page_id -> compact set of candidate macro boundary IDs)`
    /// so out-of-order tiering or remote receives trigger mirror-mount/publish as
    /// soon as the last missing fine page lands on the destination tier.
    fine_to_template_boundaries: ScopedFineMap<MacroNamespace>,
    /// Local-only templates for incomplete sub-macro / partial-page tail blocks
    /// `(namespace, tail_page_id) -> (fine_page_ids, macro_index, valid_tokens, lru_seq)`.
    /// Strictly local (never exposed to Redis `:gb:` or `is_macro_boundary_id`).
    incomplete_block_templates: HashMap<(MacroNamespace, u64), (Vec<u64>, u32, u32, u64), ahash::RandomState>,
    incomplete_template_lru: std::collections::VecDeque<(u64, (MacroNamespace, u64))>,
    fine_to_incomplete_templates: ScopedFineMap<MacroNamespace>,
    /// Bounded single-node per-rank DCP stripe assembly table keyed by
    /// `(namespace, correlation, layout, storage_class, stride)` so separately-staged
    /// local DCP ranks unify onto the exact same global boundary `macro_page_id`.
    pending_stripe_assemblies: HashMap<PendingStripeAssemblyKey, (std::collections::BTreeMap<u32, AssembledLocalStripe>, u64), ahash::RandomState>,
    /// Macro blocks currently in preflight/Redis-withdraw eviction; keeps their
    /// `fine_to_macros` and `checkpoint_to_macros` refcounts live until Redis
    /// withdrawal confirms.
    evicting: HashSet<MacroBlockKey, ahash::RandomState>,
}

impl MacroDirectoryState {
    #[inline]
    fn current_epoch(&self) -> u64 {
        let interval = (self.blocks.len() as u64).saturating_mul(8).max(64);
        self.accesses / interval
    }

    #[inline]
    fn evict_order_key(entry: &MacroBlockEntry, tier: u8) -> MacroEvictOrderKey {
        MacroEvictOrderKey {
            tier,
            touched: entry.touched,
            rev_macro_index: std::cmp::Reverse(entry.macro_index),
            macro_page_id: entry.key.macro_page_id,
            scope: entry.key.scope.clone(),
        }
    }

    fn index_block_evict_and_secondary(&mut self, entry: &mut MacroBlockEntry) {
        let anchor = entry.key.scope.anchor_location.clone();
        let loc_idx = self.evict_index.entry(anchor).or_default();
        let tier = entry.frequency_tier(loc_idx.epoch);
        entry.indexed_tier = tier;
        loc_idx.order.insert(Self::evict_order_key(entry, tier));

        let ns_key = (entry.key.scope.namespace(), entry.key.macro_page_id);
        let keys = self.ns_boundary_blocks.entry(ns_key).or_default();
        if !keys.contains(&entry.key) {
            keys.push(entry.key.clone());
        }
        for (_, ckpt_rk) in &entry.attached_checkpoints {
            self.checkpoint_location_blocks
                .entry(ckpt_rk.location.clone())
                .or_insert_with(|| HashSet::with_hasher(ahash::RandomState::default()))
                .insert(entry.key.clone());
        }
    }

    fn unindex_block_evict_and_secondary(&mut self, entry: &MacroBlockEntry) {
        let anchor = &entry.key.scope.anchor_location;
        let remove_loc = if let Some(loc_idx) = self.evict_index.get_mut(anchor) {
            loc_idx.order.remove(&Self::evict_order_key(entry, entry.indexed_tier));
            loc_idx.order.is_empty()
        } else {
            false
        };
        if remove_loc {
            self.evict_index.remove(anchor);
        }
        let ns_key = (entry.key.scope.namespace(), entry.key.macro_page_id);
        let remove_ns = if let Some(keys) = self.ns_boundary_blocks.get_mut(&ns_key) {
            keys.retain(|k| k != &entry.key);
            keys.is_empty()
        } else {
            false
        };
        if remove_ns {
            self.ns_boundary_blocks.remove(&ns_key);
        }
        for (_, ckpt_rk) in &entry.attached_checkpoints {
            let remove_ckpt_loc = if let Some(set) = self.checkpoint_location_blocks.get_mut(&ckpt_rk.location) {
                set.remove(&entry.key);
                set.is_empty()
            } else {
                false
            };
            if remove_ckpt_loc {
                self.checkpoint_location_blocks.remove(&ckpt_rk.location);
            }
        }
    }

    fn sync_location_epoch(&mut self, anchor_location: &Location) {
        let current_epoch = self.current_epoch();
        let needs_sync = self
            .evict_index
            .get(anchor_location)
            .is_some_and(|loc_idx| loc_idx.epoch != current_epoch);
        if !needs_sync {
            return;
        }
        // Only entries with `indexed_tier >= 1` can decay when `current_epoch`
        // advances; tier-0 one-shot blocks stay at tier 0 without touching them.
        let mut moved: Vec<(MacroEvictOrderKey, MacroEvictOrderKey, MacroBlockKey, u8)> = Vec::new();
        if let Some(loc_idx) = self.evict_index.get_mut(anchor_location) {
            loc_idx.epoch = current_epoch;
            let candidates: Vec<MacroEvictOrderKey> = loc_idx
                .order
                .iter()
                .filter(|k| k.tier > 0)
                .cloned()
                .collect();
            for old_key in candidates {
                let bkey = MacroBlockKey {
                    scope: old_key.scope.clone(),
                    macro_page_id: old_key.macro_page_id,
                };
                if let Some(entry) = self.blocks.get(&bkey) {
                    let new_tier = entry.frequency_tier(current_epoch);
                    if new_tier != old_key.tier {
                        let new_key = Self::evict_order_key(entry, new_tier);
                        moved.push((old_key, new_key, bkey, new_tier));
                    }
                }
            }
            for (old_key, new_key, bkey, new_tier) in moved {
                loc_idx.order.remove(&old_key);
                loc_idx.order.insert(new_key);
                if let Some(entry) = self.blocks.get_mut(&bkey) {
                    entry.indexed_tier = new_tier;
                }
            }
        }
    }
}

impl MacroDirectory {
    const MAX_PENDING_STRIPE_ASSEMBLIES: usize = 1024;

    fn index_template_fines(
        fine_to_template_boundaries: &mut ScopedFineMap<MacroNamespace>,
        namespace: &MacroNamespace,
        macro_page_id: u64,
        fine_ids: &[u64],
    ) {
        if fine_ids.is_empty() {
            return;
        }
        let inner = fine_to_template_boundaries
            .entry(namespace.clone())
            .or_insert_with(|| HashMap::with_hasher(ahash::RandomState::default()));
        for &fine_id in fine_ids {
            inner
                .entry(fine_id)
                .and_modify(|set| set.insert(macro_page_id))
                .or_insert(CompactU64Set::One(macro_page_id));
        }
    }

    fn unindex_template_fines(
        fine_to_template_boundaries: &mut ScopedFineMap<MacroNamespace>,
        namespace: &MacroNamespace,
        macro_page_id: u64,
        fine_ids: &[u64],
    ) {
        let remove_ns = if let Some(inner) = fine_to_template_boundaries.get_mut(namespace) {
            for &fine_id in fine_ids {
                let became_empty = inner
                    .get_mut(&fine_id)
                    .is_some_and(|set| set.remove_became_empty(macro_page_id));
                if became_empty {
                    inner.remove(&fine_id);
                }
            }
            inner.is_empty()
        } else {
            false
        };
        if remove_ns {
            fine_to_template_boundaries.remove(namespace);
        }
    }

    fn insert_scope_fines(
        fine_to_macros: &mut ScopedFineMap<MacroScope>,
        scope: &MacroScope,
        macro_page_id: u64,
        fine_ids: &[u64],
    ) {
        if fine_ids.is_empty() {
            return;
        }
        let inner = fine_to_macros
            .entry(scope.clone())
            .or_insert_with(|| HashMap::with_hasher(ahash::RandomState::default()));
        for &fine_id in fine_ids {
            inner
                .entry(fine_id)
                .and_modify(|set| set.insert(macro_page_id))
                .or_insert(CompactU64Set::One(macro_page_id));
        }
    }

    /// True iff `(namespace, page_id)` is the boundary page of at least one
    /// currently mounted or discovered logical macro block on this MM.
    #[inline]
    pub fn is_macro_boundary_id(&self, namespace: &MacroNamespace, page_id: u64) -> bool {
        let guard = self.state.read();
        let key = (namespace.clone(), page_id);
        guard.boundary_index.contains_key(&key)
            || guard.full_block_templates.contains_key(&key)
    }

    /// Return `(fine_page_ids, macro_index)` template for a mounted macro boundary
    /// so tier copies (e.g. Device -> Host -> File or Prefill GPU -> Decode GPU)
    /// can mirror-mount the same logical macro block on the destination tier.
    pub fn block_template_for_boundary(
        &self,
        namespace: &MacroNamespace,
        page_id: u64,
    ) -> Option<(Vec<u64>, u32)> {
        let guard = self.state.read();
        let key = (namespace.clone(), page_id);
        guard
            .boundary_index
            .get(&key)
            .map(|(_, fines, idx)| (fines.clone(), *idx))
            .or_else(|| {
                guard
                    .full_block_templates
                    .get(&key)
                    .map(|(fines, idx, _)| (fines.clone(), *idx))
            })
    }

    /// Prefer the complete `K`-page global template when available (e.g. full-stripe
    /// DCP adoption or remote PrefixWork discovery), falling back to `boundary_index`.
    pub fn full_block_template_for_boundary(
        &self,
        namespace: &MacroNamespace,
        page_id: u64,
    ) -> Option<(Vec<u64>, u32)> {
        let guard = self.state.read();
        let key = (namespace.clone(), page_id);
        guard
            .full_block_templates
            .get(&key)
            .map(|(fines, idx, _)| (fines.clone(), *idx))
            .or_else(|| {
                guard
                    .boundary_index
                    .get(&key)
                    .map(|(_, fines, idx)| (fines.clone(), *idx))
            })
    }

    /// Record a complete `K`-page global template (e.g. during full-stripe DCP
    /// adoption or remote `PrefixWork` discovery on a Decode node).
    /// Eviction strictly targets the oldest inactive (unmounted) template so
    /// live mounted blocks on large Host/SSD tiers never lose their templates.
    pub fn register_full_block_template(
        &self,
        namespace: &MacroNamespace,
        macro_page_id: u64,
        full_fine_ids: Vec<u64>,
        macro_index: u32,
    ) {
        if full_fine_ids.is_empty() || !full_fine_ids.contains(&macro_page_id) {
            return;
        }
        let key = (namespace.clone(), macro_page_id);
        {
            let guard = self.state.read();
            if let Some((existing_fines, existing_idx, _)) = guard.full_block_templates.get(&key) {
                if existing_fines.len() >= full_fine_ids.len() && *existing_idx == macro_index {
                    return;
                }
            }
        }
        let mut guard = self.state.write();
        guard.template_clock = guard.template_clock.saturating_add(1).max(1);
        let seq = guard.template_clock;
        if let Some((existing_fines, existing_idx, existing_seq)) = guard.full_block_templates.get_mut(&key) {
            if existing_fines.len() >= full_fine_ids.len() && *existing_idx == macro_index {
                *existing_seq = seq;
                guard.template_lru.push_back((seq, key));
                return;
            }
        }
        if !guard.full_block_templates.contains_key(&key)
            && guard.full_block_templates.len() >= crate::global_param::limits::DEFAULT_TABLE_LIMIT
        {
            let mut evict_key = None;
            let max_pops = guard.template_lru.len();
            for _ in 0..max_pops {
                let Some((cand_seq, cand_key)) = guard.template_lru.pop_front() else {
                    break;
                };
                let Some((_, _, stored_seq)) = guard.full_block_templates.get(&cand_key) else {
                    continue;
                };
                if *stored_seq != cand_seq {
                    continue;
                }
                if guard.boundary_index.contains_key(&cand_key) {
                    // Keep active mounted templates in the LRU tail without O(M) rescans.
                    guard.template_lru.push_back((cand_seq, cand_key));
                    continue;
                }
                evict_key = Some(cand_key);
                break;
            }
            if let Some(evict_key) = evict_key {
                if let Some((old_fines, _, _)) = guard.full_block_templates.remove(&evict_key) {
                    Self::unindex_template_fines(
                        &mut guard.fine_to_template_boundaries,
                        &evict_key.0,
                        evict_key.1,
                        &old_fines,
                    );
                }
            }
        }
        Self::index_template_fines(
            &mut guard.fine_to_template_boundaries,
            namespace,
            macro_page_id,
            &full_fine_ids,
        );
        guard.template_lru.push_back((seq, key.clone()));
        guard
            .full_block_templates
            .insert(key, (full_fine_ids, macro_index, seq));
    }

    /// Record a strictly local incomplete sub-macro / partial-page tail template
    /// so L1->L2->L3 tiering and reverse `Decode -> Prefill` preload mirror-mount
    /// the tail into `MacroDirectory` uniformly without publishing to Redis `:gb:`.
    pub fn register_incomplete_block_template(
        &self,
        namespace: &MacroNamespace,
        tail_page_id: u64,
        fine_ids: Vec<u64>,
        macro_index: u32,
        valid_tokens: u32,
    ) {
        if fine_ids.is_empty() || !fine_ids.contains(&tail_page_id) {
            return;
        }
        let key = (namespace.clone(), tail_page_id);
        {
            let guard = self.state.read();
            if let Some((existing_fines, existing_idx, existing_tokens, _)) =
                guard.incomplete_block_templates.get(&key)
            {
                if existing_fines.len() >= fine_ids.len()
                    && *existing_idx == macro_index
                    && *existing_tokens >= valid_tokens
                {
                    return;
                }
            }
        }
        let mut guard = self.state.write();
        guard.template_clock = guard.template_clock.saturating_add(1).max(1);
        let seq = guard.template_clock;
        if !guard.incomplete_block_templates.contains_key(&key)
            && guard.incomplete_block_templates.len()
                >= crate::global_param::limits::DEFAULT_TABLE_LIMIT
        {
            let mut evict_key = None;
            let max_pops = guard.incomplete_template_lru.len();
            for _ in 0..max_pops {
                let Some((cand_seq, cand_key)) = guard.incomplete_template_lru.pop_front() else {
                    break;
                };
                let Some((_, _, _, stored_seq)) = guard.incomplete_block_templates.get(&cand_key) else {
                    continue;
                };
                if *stored_seq != cand_seq {
                    continue;
                }
                if guard.ns_boundary_blocks.contains_key(&cand_key) {
                    guard.incomplete_template_lru.push_back((cand_seq, cand_key));
                    continue;
                }
                evict_key = Some(cand_key);
                break;
            }
            if let Some(evict_key) = evict_key {
                if let Some((old_fines, _, _, _)) =
                    guard.incomplete_block_templates.remove(&evict_key)
                {
                    Self::unindex_template_fines(
                        &mut guard.fine_to_incomplete_templates,
                        &evict_key.0,
                        evict_key.1,
                        &old_fines,
                    );
                }
            }
        }
        Self::index_template_fines(
            &mut guard.fine_to_incomplete_templates,
            namespace,
            tail_page_id,
            &fine_ids,
        );
        guard.incomplete_template_lru.push_back((seq, key.clone()));
        guard
            .incomplete_block_templates
            .insert(key, (fine_ids, macro_index, valid_tokens, seq));
    }

    /// Return all local incomplete tail boundary IDs whose template includes `fine_page_id`.
    pub fn incomplete_template_boundaries_for_fine_page(
        &self,
        namespace: &MacroNamespace,
        fine_page_id: u64,
    ) -> Vec<u64> {
        let guard = self.state.read();
        let mut out: Vec<u64> = guard
            .fine_to_incomplete_templates
            .get(namespace)
            .and_then(|inner| inner.get(&fine_page_id))
            .map(CompactU64Set::to_vec)
            .unwrap_or_default();
        let key = (namespace.clone(), fine_page_id);
        if guard.incomplete_block_templates.contains_key(&key) && !out.contains(&fine_page_id) {
            out.push(fine_page_id);
        }
        out
    }

    pub fn incomplete_block_template_for_boundary(
        &self,
        namespace: &MacroNamespace,
        tail_page_id: u64,
    ) -> Option<(Vec<u64>, u32, u32)> {
        self.state
            .read()
            .incomplete_block_templates
            .get(&(namespace.clone(), tail_page_id))
            .map(|(fines, idx, valid_tokens, _)| (fines.clone(), *idx, *valid_tokens))
    }

    /// Collect any mounted incomplete tail blocks in `namespace` covering `fine_page_id`
    /// so reverse/peer preload frames piggyback local sub-macro & partial-tail metadata.
    pub fn mounted_incomplete_blocks_for_fine_page(
        &self,
        namespace: &MacroNamespace,
        fine_page_id: u64,
    ) -> Vec<(u64, u32, Vec<u64>, u32)> {
        let guard = self.state.read();
        let mut out = Vec::new();
        let mut seen = HashSet::with_hasher(ahash::RandomState::default());
        if let Some(boundaries) = guard
            .fine_to_incomplete_templates
            .get(namespace)
            .and_then(|inner| inner.get(&fine_page_id))
        {
            boundaries.for_each(|tail_id| {
                if !seen.insert(tail_id) {
                    return;
                }
                if let Some((fines, macro_index, valid_tokens, _)) = guard
                    .incomplete_block_templates
                    .get(&(namespace.clone(), tail_id))
                {
                    out.push((tail_id, *macro_index, fines.clone(), *valid_tokens));
                }
            });
        }
        out
    }

    /// Return all known macro boundary IDs whose template includes `fine_page_id`.
    pub fn template_boundaries_for_fine_page(
        &self,
        namespace: &MacroNamespace,
        fine_page_id: u64,
    ) -> Vec<u64> {
        let guard = self.state.read();
        let key = (namespace.clone(), fine_page_id);
        let mut out: Vec<u64> = guard
            .fine_to_template_boundaries
            .get(namespace)
            .and_then(|inner| inner.get(&fine_page_id))
            .map(CompactU64Set::to_vec)
            .unwrap_or_default();
        if (guard.boundary_index.contains_key(&key)
            || guard.full_block_templates.contains_key(&key))
            && !out.contains(&fine_page_id)
        {
            out.push(fine_page_id);
        }
        out
    }

    /// Single-lock check used by fine-page reclaim cursors to skip pages mounted
    /// in any live macro block or attached as a macro boundary checkpoint.
    pub fn is_fine_or_checkpoint_protected(
        &self,
        scope: &MacroScope,
        page: &PageIdentity,
        key: &ReplicaKey,
    ) -> bool {
        let guard = self.state.read();
        if guard
            .fine_to_macros
            .get(scope)
            .is_some_and(|inner| inner.contains_key(&page.page_id))
        {
            return true;
        }
        guard
            .checkpoint_to_macros
            .get(&(page.clone(), key.clone()))
            .is_some_and(|set| !set.is_empty())
    }

    /// Return all live parent macro block IDs in `scope` containing `fine_page_id`.
    pub fn parent_macro_blocks_for_fine_page(&self, scope: &MacroScope, fine_page_id: u64) -> Vec<u64> {
        self.state
            .read()
            .fine_to_macros
            .get(scope)
            .and_then(|inner| inner.get(&fine_page_id))
            .map(CompactU64Set::to_vec)
            .unwrap_or_default()
    }

    /// Return all live `(MacroScope, macro_page_id)` pairs referencing `(page, key)` as a checkpoint.
    pub fn parent_macro_blocks_for_checkpoint(
        &self,
        page: &PageIdentity,
        key: &ReplicaKey,
    ) -> Vec<(MacroScope, u64)> {
        self.state
            .read()
            .checkpoint_to_macros
            .get(&(page.clone(), key.clone()))
            .map(|set| set.iter().map(|k| (k.scope.clone(), k.macro_page_id)).collect())
            .unwrap_or_default()
    }

    /// Deterministically resolve the positive dense KV token-page size registered
    /// for `parameter` (matching exact parameter or its shared prefix before `:`).
    /// Never falls back across unrelated model parameters.
    pub fn token_page_size_for_parameter(&self, parameter: &str) -> Option<usize> {
        let guard = self.state.read();
        let mut exact_or_prefix: Option<(&str, usize)> = None;
        let param_base = parameter.rsplit_once(':').map(|(p, _)| p).unwrap_or(parameter);
        for ((param, _, _, _), &ps) in &guard.component_page_tokens {
            if ps == 0 {
                continue;
            }
            let p_str = param.as_ref();
            if p_str == parameter
                || p_str == param_base
                || parameter.starts_with(p_str)
                || p_str.starts_with(param_base)
            {
                if exact_or_prefix.is_none_or(|(best_p, _)| p_str < best_p) {
                    exact_or_prefix = Some((p_str, ps));
                }
            }
        }
        exact_or_prefix.map(|(_, ps)| ps)
    }

    /// Deterministically resolve the KV `MacroNamespace` and positive token-page
    /// size belonging to a checkpoint parameter on the same model `revision`.
    /// Never falls back across unrelated model revisions.
    pub fn resolve_kv_namespace_for_checkpoint(
        &self,
        ckpt_parameter: &str,
        ckpt_revision: &str,
    ) -> Option<(MacroNamespace, usize)> {
        let guard = self.state.read();
        let param_base = ckpt_parameter
            .rsplit_once(':')
            .map(|(p, _)| p)
            .unwrap_or(ckpt_parameter);
        let mut exact_rev_param: Option<(MacroNamespace, usize)> = None;
        let mut same_rev: Option<(MacroNamespace, usize)> = None;
        for ((param, rev, schema, _), &ps) in &guard.component_page_tokens {
            if ps == 0 || rev.as_ref() != ckpt_revision {
                continue;
            }
            let candidate = MacroNamespace::new(param.clone(), rev.clone(), schema.clone());
            let p_str = param.as_ref();
            let matches_param = p_str == ckpt_parameter
                || p_str == param_base
                || ckpt_parameter.starts_with(p_str)
                || p_str.starts_with(param_base);
            if matches_param {
                if exact_rev_param.as_ref().is_none_or(|(best, _)| &candidate < best) {
                    exact_rev_param = Some((candidate, ps));
                }
            } else if same_rev.as_ref().is_none_or(|(best, _)| &candidate < best) {
                same_rev = Some((candidate, ps));
            }
        }
        exact_rev_param.or(same_rev)
    }

    /// Attach the boundary Linear/SWA checkpoint small-page(s) to every live
    /// macro block in `namespace` whose boundary is `macro_page_id` (and retain
    /// a namespace-isolated binding so later tier mirror-mounts inherit the same
    /// checkpoint refcount without ever evicting live mounted bindings).
    pub fn attach_boundary_checkpoint(
        &self,
        namespace: &MacroNamespace,
        macro_page_id: u64,
        checkpoints: Vec<(PageIdentity, ReplicaKey)>,
    ) {
        if checkpoints.is_empty() {
            return;
        }
        let mut guard = self.state.write();
        guard.namespaces_with_checkpoints.insert(namespace.clone());
        guard.template_clock = guard.template_clock.saturating_add(1).max(1);
        let seq = guard.template_clock;
        let key = (namespace.clone(), macro_page_id);
        if !guard.macro_checkpoints.contains_key(&key)
            && guard.macro_checkpoints.len() >= crate::global_param::limits::DEFAULT_TABLE_LIMIT
        {
            let mut evict_key = None;
            let max_pops = guard.checkpoint_lru.len();
            for _ in 0..max_pops {
                let Some((cand_seq, cand_key)) = guard.checkpoint_lru.pop_front() else {
                    break;
                };
                let Some((_, stored_seq)) = guard.macro_checkpoints.get(&cand_key) else {
                    continue;
                };
                if *stored_seq != cand_seq {
                    continue;
                }
                if guard.boundary_index.contains_key(&cand_key)
                    || guard.ns_boundary_blocks.contains_key(&cand_key)
                {
                    guard.checkpoint_lru.push_back((cand_seq, cand_key));
                    continue;
                }
                evict_key = Some(cand_key);
                break;
            }
            if let Some(evict_key) = evict_key {
                guard.macro_checkpoints.remove(&evict_key);
            }
        }
        let (slot, slot_seq) = guard
            .macro_checkpoints
            .entry(key.clone())
            .or_insert_with(|| (Vec::new(), seq));
        *slot_seq = seq;
        for pair in &checkpoints {
            if !slot.contains(pair) {
                slot.push(pair.clone());
            }
        }
        guard.checkpoint_lru.push_back((seq, key.clone()));
        let matched_keys: Vec<MacroBlockKey> = guard
            .ns_boundary_blocks
            .get(&key)
            .cloned()
            .unwrap_or_default();
        for bkey in &matched_keys {
            if let Some(entry) = guard.blocks.get_mut(bkey) {
                for pair in &checkpoints {
                    if !entry.attached_checkpoints.contains(pair) {
                        entry.attached_checkpoints.push(pair.clone());
                    }
                }
            }
        }
        for bkey in &matched_keys {
            for pair in &checkpoints {
                guard
                    .checkpoint_to_macros
                    .entry(pair.clone())
                    .or_default()
                    .insert(bkey.clone());
                guard
                    .checkpoint_location_blocks
                    .entry(pair.1.location.clone())
                    .or_insert_with(|| HashSet::with_hasher(ahash::RandomState::default()))
                    .insert(bkey.clone());
            }
        }
    }

    /// Reference count of live macro blocks mounting this boundary checkpoint small-page.
    pub fn checkpoint_refcount(&self, page: &PageIdentity, key: &ReplicaKey) -> usize {
        self.state
            .read()
            .checkpoint_to_macros
            .get(&(page.clone(), key.clone()))
            .map_or(0, HashSet::len)
    }

    /// Atomically transfer boundary checkpoint attachment and refcount from a
    /// retiring tier replica `(page, old_key)` (e.g. Host) to its colder backup
    /// replica `(page, new_key)` (e.g. SSD), so Host offload retires the Host
    /// checkpoint slot cleanly without evicting any referencing KV macro blocks.
    pub fn rebind_checkpoint_replica(
        &self,
        page: &PageIdentity,
        old_key: &ReplicaKey,
        new_key: &ReplicaKey,
    ) -> bool {
        if old_key == new_key {
            return false;
        }
        let mut guard = self.state.write();
        let old_pair = (page.clone(), old_key.clone());
        let Some(parents) = guard.checkpoint_to_macros.remove(&old_pair) else {
            return false;
        };
        let new_pair = (page.clone(), new_key.clone());
        let mut updated_ns_keys: Vec<(MacroNamespace, u64)> = Vec::new();
        for bkey in &parents {
            if let Some(entry) = guard.blocks.get_mut(bkey) {
                entry.attached_checkpoints.retain(|pair| pair != &old_pair);
                if !entry.attached_checkpoints.contains(&new_pair) {
                    entry.attached_checkpoints.push(new_pair.clone());
                }
            }
            let remove_old_loc = if let Some(set) = guard.checkpoint_location_blocks.get_mut(&old_key.location) {
                set.remove(bkey);
                set.is_empty()
            } else {
                false
            };
            if remove_old_loc {
                guard.checkpoint_location_blocks.remove(&old_key.location);
            }
            guard
                .checkpoint_location_blocks
                .entry(new_key.location.clone())
                .or_insert_with(|| HashSet::with_hasher(ahash::RandomState::default()))
                .insert(bkey.clone());
            let ns_key = (bkey.scope.namespace(), bkey.macro_page_id);
            if !updated_ns_keys.contains(&ns_key) {
                updated_ns_keys.push(ns_key);
            }
        }
        for ns_key in updated_ns_keys {
            if let Some((slot, _)) = guard.macro_checkpoints.get_mut(&ns_key) {
                slot.retain(|pair| pair != &old_pair);
                if !slot.contains(&new_pair) {
                    slot.push(new_pair.clone());
                }
            }
        }
        guard
            .checkpoint_to_macros
            .entry(new_pair)
            .or_default()
            .extend(parents);
        true
    }

    /// Whether `namespace` has ever attached boundary Linear/SWA checkpoints.
    #[inline]
    pub fn has_boundary_checkpoints_for_namespace(&self, namespace: &MacroNamespace) -> bool {
        self.state.read().namespaces_with_checkpoints.contains(namespace)
    }

    /// Record whether `target` is a Redis `publish_owner` per `ComponentParallelDomain`.
    pub fn register_target_publish_owner(&self, target: &ReplicaKey, is_owner: bool) {
        let mut guard = self.state.write();
        if is_owner {
            guard.non_publish_owner_targets.remove(target);
        } else {
            guard.non_publish_owner_targets.insert(target.clone());
        }
    }

    #[inline]
    pub fn is_target_publish_owner(&self, target: &ReplicaKey) -> bool {
        let guard = self.state.read();
        guard.non_publish_owner_targets.is_empty()
            || !guard.non_publish_owner_targets.contains(target)
    }

    /// Record the `ComponentTokenShard` (`Full` vs `Cyclic` DCP token shard)
    /// owned by `target` from `ComponentParallelDomain`.
    pub fn register_target_token_shard(
        &self,
        target: &ReplicaKey,
        shard: crate::service::models::ComponentTokenShard,
    ) {
        let mut guard = self.state.write();
        if shard.is_full() {
            guard.target_token_shards.remove(target);
        } else {
            guard.target_token_shards.insert(target.clone(), shard);
        }
    }

    #[inline]
    pub fn registered_target_token_shard(
        &self,
        target: &ReplicaKey,
    ) -> crate::service::models::ComponentTokenShard {
        let guard = self.state.read();
        if guard.target_token_shards.is_empty() {
            return crate::service::models::ComponentTokenShard::Full;
        }
        guard
            .target_token_shards
            .get(target)
            .cloned()
            .unwrap_or_default()
    }

    /// Select eviction-ordered macro blocks whose attached Linear/SWA boundary
    /// checkpoint resides on `checkpoint_location` (fallback when the checkpoint
    /// pool itself experiences capacity pressure).
    pub fn eviction_candidates_for_checkpoint_location(
        &self,
        checkpoint_location: &Location,
    ) -> Vec<MacroBlockEntry> {
        self.eviction_candidates_for_checkpoint_locations(std::slice::from_ref(checkpoint_location))
    }

    /// Select eviction-ordered macro blocks whose attached Linear/SWA boundary
    /// checkpoint resides on any location in `checkpoint_locations` (aligned
    /// checkpoint pool group).
    pub fn eviction_candidates_for_checkpoint_locations(
        &self,
        checkpoint_locations: &[Location],
    ) -> Vec<MacroBlockEntry> {
        if checkpoint_locations.is_empty() {
            return Vec::new();
        }
        let guard = self.state.read();
        let mut seen: HashSet<&MacroBlockKey, ahash::RandomState> =
            HashSet::with_hasher(ahash::RandomState::default());
        let mut entries: Vec<MacroBlockEntry> = Vec::new();
        for loc in checkpoint_locations {
            let Some(keys) = guard.checkpoint_location_blocks.get(loc) else {
                continue;
            };
            for bkey in keys {
                if !seen.insert(bkey) || guard.evicting.contains(bkey) {
                    continue;
                }
                if let Some(entry) = guard.blocks.get(bkey) {
                    entries.push(entry.clone());
                }
            }
        }
        entries.sort_by(|a, b| {
            a.touched
                .cmp(&b.touched)
                .then_with(|| b.macro_index.cmp(&a.macro_index))
                .then_with(|| a.key.macro_page_id.cmp(&b.key.macro_page_id))
        });
        entries
    }

    /// Partition all fine pages of `mounts` (sharing `macro_page_id`) into:
    /// - `global_releasable`: fine pages exclusively owned by `macro_page_id`
    ///   across all live macro blocks;
    /// - `tier_only_releasable`: `(fine_id, tier)` pairs solo on `tier` while
    ///   still mounted by a sibling macro block elsewhere.
    pub fn classify_macro_group_releasable_fines(
        &self,
        namespace: &MacroNamespace,
        macro_page_id: u64,
        mounts: &[MacroBlockEntry],
    ) -> (Vec<u64>, Vec<(u64, Location)>) {
        let guard = self.state.read();
        let mut seen: HashSet<u64, ahash::RandomState> =
            HashSet::with_hasher(ahash::RandomState::default());
        let mut global_releasable = Vec::new();
        let mut tier_only_releasable = Vec::new();
        for mount in mounts {
            for &fine_id in &mount.fine_page_ids {
                if !seen.insert(fine_id) {
                    continue;
                }
                let has_other_live_macro = guard
                    .fine_to_template_boundaries
                    .get(namespace)
                    .and_then(|inner| inner.get(&fine_id))
                    .is_some_and(|ids| {
                        ids.any(|other| {
                            other != macro_page_id
                                && guard.boundary_index.contains_key(&(namespace.clone(), other))
                        })
                    });
                let mut solo_tiers: Vec<Location> = Vec::new();
                let mut shared_on_any_mount = has_other_live_macro;
                for m in mounts {
                    if !m.fine_page_ids.contains(&fine_id) {
                        continue;
                    }
                    let solo = guard
                        .fine_to_macros
                        .get(&m.key.scope)
                        .and_then(|inner| inner.get(&fine_id))
                        .is_none_or(|parents| parents.is_solo(macro_page_id));
                    if solo {
                        solo_tiers.push(m.key.scope.anchor_location.clone());
                    } else {
                        shared_on_any_mount = true;
                    }
                }
                if !shared_on_any_mount {
                    global_releasable.push(fine_id);
                } else {
                    for tier in solo_tiers {
                        tier_only_releasable.push((fine_id, tier));
                    }
                }
            }
        }
        (global_releasable, tier_only_releasable)
    }

    /// Register the token-page granularity for a `(parameter, revision, schema, component)`.
    /// Passing `page_tokens > 0` enables token-based macro folding (`macro_page_tokens / page_tokens`);
    /// passing `0` explicitly opts the component out of macro folding (e.g. `state_slots` / `window_pages`).
    pub fn register_component_page_tokens(
        &self,
        parameter: &Arc<str>,
        revision: &Arc<str>,
        schema: &Arc<str>,
        component: &Arc<str>,
        page_tokens: usize,
    ) {
        {
            let guard = self.state.read();
            if guard
                .component_page_tokens
                .get(&(parameter.clone(), revision.clone(), schema.clone(), component.clone()))
                .copied()
                == Some(page_tokens)
            {
                return;
            }
        }
        let mut guard = self.state.write();
        if guard.component_page_tokens.len() < 65_536 {
            guard.component_page_tokens.insert(
                (parameter.clone(), revision.clone(), schema.clone(), component.clone()),
                page_tokens,
            );
        }
    }

    pub fn register_target_page_stripe(
        &self,
        target: &ReplicaKey,
        stripe: crate::service::models::PageStripe,
    ) {
        {
            let guard = self.state.read();
            if stripe.is_full() {
                if !guard.target_page_stripes.contains_key(target) {
                    return;
                }
            } else if guard.target_page_stripes.get(target).copied() == Some(stripe) {
                return;
            }
        }
        let mut guard = self.state.write();
        if stripe.is_full() {
            guard.target_page_stripes.remove(target);
        } else if guard.target_page_stripes.len() < 65_536 {
            guard.target_page_stripes.insert(target.clone(), stripe);
        }
    }

    pub fn register_prepare_component_metadata(
        &self,
        entries: &[(&PageIdentity, &ReplicaKey, usize, crate::service::models::PageStripe)],
    ) {
        if entries.is_empty() {
            return;
        }
        let needs_update = {
            let guard = self.state.read();
            entries.iter().any(|&(page, target, page_tokens, stripe)| {
                let token_matches = guard
                    .component_page_tokens
                    .get(&(
                        page.parameter.clone(),
                        page.revision.clone(),
                        page.schema.clone(),
                        page.component.clone(),
                    ))
                    .copied()
                    == Some(page_tokens);
                let stripe_matches = if stripe.is_full() {
                    !guard.target_page_stripes.contains_key(target)
                } else {
                    guard.target_page_stripes.get(target).copied() == Some(stripe)
                };
                !token_matches || !stripe_matches
            })
        };
        if !needs_update {
            return;
        }
        let mut guard = self.state.write();
        for &(page, target, page_tokens, stripe) in entries {
            if guard.component_page_tokens.len() < 65_536 {
                guard.component_page_tokens.insert(
                    (
                        page.parameter.clone(),
                        page.revision.clone(),
                        page.schema.clone(),
                        page.component.clone(),
                    ),
                    page_tokens,
                );
            }
            if stripe.is_full() {
                guard.target_page_stripes.remove(target);
            } else if guard.target_page_stripes.len() < 65_536 {
                guard.target_page_stripes.insert(target.clone(), stripe);
            }
        }
    }

    pub fn registered_target_page_stripe(
        &self,
        target: &ReplicaKey,
    ) -> crate::service::models::PageStripe {
        self.state
            .read()
            .target_page_stripes
            .get(target)
            .copied()
            .unwrap_or(crate::service::models::PageStripe::FULL)
    }

    /// True iff this MM locally registers every cyclic stripe `0..stripe.stride`
    /// for `target`'s `(endpoint, epoch, layout, storage_class)` domain.
    /// Always returns `true` for non-striped (`stripe.is_full()`) targets.
    /// When a single DP spans multiple nodes with split DCP stripes, each node
    /// owns only a strict subset (`distinct_firsts.len() < stride`), returning
    /// `false` so macro publishing cleanly falls back to fine-page publication.
    pub fn has_complete_local_stripes_for(&self, target: &ReplicaKey) -> bool {
        let guard = self.state.read();
        let Some(stripe) = guard.target_page_stripes.get(target).copied() else {
            return true;
        };
        if stripe.is_full() {
            return true;
        }
        let target_disc = std::mem::discriminant(&target.location.storage);
        let mut firsts: HashSet<u32, ahash::RandomState> =
            HashSet::with_capacity_and_hasher(stripe.stride as usize, ahash::RandomState::default());
        for (other, other_stripe) in &guard.target_page_stripes {
            if other.location.endpoint == target.location.endpoint
                && other.location.epoch == target.location.epoch
                && other.layout == target.layout
                && std::mem::discriminant(&other.location.storage) == target_disc
                && other_stripe.stride == stripe.stride
                && other_stripe.first < stripe.stride
            {
                firsts.insert(other_stripe.first);
            }
        }
        firsts.len() == stripe.stride as usize
    }

    /// Record one locally-staged DCP stripe sequence on a single-node complete-stripe
    /// MM and, once all `stride` stripes for the same correlation key have arrived,
    /// return the interleaved global logical sequence plus every stripe's anchor info
    /// so all stripes mount under the exact same global boundary `macro_page_id`.
    pub fn record_and_try_assemble_local_stripe(
        &self,
        namespace: &MacroNamespace,
        correlation: &str,
        anchor_component: Arc<str>,
        anchor_key: ReplicaKey,
        stripe: crate::service::models::PageStripe,
        sequence: Vec<u64>,
    ) -> Option<(Vec<u64>, Vec<AssembledLocalStripe>)> {
        if stripe.is_full() || correlation.is_empty() || sequence.is_empty() {
            return None;
        }
        let mut guard = self.state.write();
        guard.template_clock = guard.template_clock.saturating_add(1).max(1);
        let seq = guard.template_clock;
        let key = PendingStripeAssemblyKey {
            namespace: namespace.clone(),
            correlation: correlation.to_owned(),
            layout: anchor_key.layout.clone(),
            storage_class: storage_class_tag(&anchor_key.location.storage),
            stride: stripe.stride,
        };
        if !guard.pending_stripe_assemblies.contains_key(&key)
            && guard.pending_stripe_assemblies.len() >= Self::MAX_PENDING_STRIPE_ASSEMBLIES
        {
            if let Some(evict_key) = guard
                .pending_stripe_assemblies
                .iter()
                .min_by_key(|(_, (_, ts))| *ts)
                .map(|(k, _)| k.clone())
            {
                guard.pending_stripe_assemblies.remove(&evict_key);
            }
        }
        let (entries, ts) = guard
            .pending_stripe_assemblies
            .entry(key)
            .or_insert_with(|| (std::collections::BTreeMap::new(), seq));
        *ts = seq;
        if let Some(prev) = entries.get(&stripe.first) {
            if !sequence.starts_with(&prev.sequence) && !prev.sequence.starts_with(&sequence) {
                entries.clear();
            }
        }
        entries.insert(
            stripe.first,
            AssembledLocalStripe {
                first: stripe.first,
                anchor_component,
                anchor_key,
                sequence,
            },
        );
        let stride_usize = stripe.stride as usize;
        if entries.len() < stride_usize {
            return None;
        }
        let assembled: Vec<AssembledLocalStripe> = entries.values().cloned().collect();
        let mut global_seq: Vec<Option<u64>> = Vec::new();
        for item in &assembled {
            let first = item.first as usize;
            for (local_idx, &pid) in item.sequence.iter().enumerate() {
                let gpos = local_idx * stride_usize + first;
                if gpos >= global_seq.len() {
                    global_seq.resize(gpos + 1, None);
                }
                global_seq[gpos] = Some(pid);
            }
        }
        let contiguous: Vec<u64> = global_seq
            .into_iter()
            .take_while(Option::is_some)
            .flatten()
            .collect();
        Some((contiguous, assembled))
    }

    /// Return sibling striped `ReplicaKey`s in the same storage class, layout,
    /// and cyclic `stride` with a different `first` rank (e.g. Node B `dcp1`
    /// when querying for Node A `dcp0` on a unified multi-node DP Master).
    pub fn sibling_striped_targets(&self, target: &ReplicaKey) -> Vec<ReplicaKey> {
        let guard = self.state.read();
        let Some(stripe) = guard.target_page_stripes.get(target).copied() else {
            return Vec::new();
        };
        if stripe.is_full() {
            return Vec::new();
        }
        let target_disc = std::mem::discriminant(&target.location.storage);
        guard
            .target_page_stripes
            .iter()
            .filter_map(|(other, other_stripe)| {
                (other != target
                    && other.layout == target.layout
                    && std::mem::discriminant(&other.location.storage) == target_disc
                    && other_stripe.stride == stripe.stride
                    && other_stripe.first != stripe.first)
                    .then(|| other.clone())
            })
            .collect()
    }

    /// Return sibling striped `MacroScope`s mounted for the same logical
    /// `(parameter, revision, schema, macro_page_id)` so a unified DP Master
    /// evicting an unbacked striped macro block keeps all DCP stripes in lockstep.
    pub fn sibling_striped_macro_scopes(
        &self,
        scope: &MacroScope,
        macro_page_id: u64,
        anchor_key: &ReplicaKey,
    ) -> Vec<MacroScope> {
        let guard = self.state.read();
        let Some(stripe) = guard.target_page_stripes.get(anchor_key).copied() else {
            return Vec::new();
        };
        if stripe.is_full() {
            return Vec::new();
        }
        let target_disc = std::mem::discriminant(&anchor_key.location.storage);
        let ns_key = (scope.namespace(), macro_page_id);
        let Some(keys) = guard.ns_boundary_blocks.get(&ns_key) else {
            return Vec::new();
        };
        keys.iter()
            .filter_map(|bkey| guard.blocks.get(bkey))
            .filter_map(|other| {
                if other.key.scope == *scope
                    || other.anchor_key.layout != anchor_key.layout
                    || std::mem::discriminant(&other.storage) != target_disc
                {
                    return None;
                }
                let other_stripe = guard.target_page_stripes.get(&other.anchor_key)?;
                (other_stripe.stride == stripe.stride && other_stripe.first != stripe.first)
                    .then(|| other.key.scope.clone())
            })
            .collect()
    }

    /// Look up registered fine-page token size (`Some(0)` = explicitly non-macro,
    /// `Some(ps)` = dense token-paged KV with `ps` tokens/page, `None` = unregistered).
    pub fn registered_component_page_tokens(
        &self,
        parameter: &Arc<str>,
        revision: &Arc<str>,
        schema: &Arc<str>,
        component: &Arc<str>,
    ) -> Option<usize> {
        self.state
            .read()
            .component_page_tokens
            .get(&(parameter.clone(), revision.clone(), schema.clone(), component.clone()))
            .copied()
    }

    /// Resolve effective fine pages per macro block for a specific `(parameter, revision, schema, component)`.
    pub fn effective_macro_pages_for(
        &self,
        policy: MacroPagePolicy,
        parameter: &Arc<str>,
        revision: &Arc<str>,
        schema: &Arc<str>,
        component: &Arc<str>,
    ) -> usize {
        match self.registered_component_page_tokens(parameter, revision, schema, component) {
            Some(0) => 1,
            Some(ps) => policy.effective_pages(Some(ps)),
            None => policy.effective_pages(None),
        }
    }

    /// Mount a complete logical macro block covering `fine_page_ids` under
    /// `macro_page_id` (typically `fine_page_ids[K - 1]`).
    /// Increments `macro_refcount` for every constituent fine page atomically.
    pub fn mount_block(
        &self,
        scope: MacroScope,
        macro_page_id: u64,
        fine_page_ids: Vec<u64>,
        anchor_component: Arc<str>,
        anchor_key: ReplicaKey,
        macro_index: u32,
        published: bool,
    ) -> Result<MountOutcome> {
        self.mount_block_with_boundary(
            scope,
            macro_page_id,
            fine_page_ids,
            anchor_component,
            anchor_key,
            macro_index,
            published,
            true,
        )
    }

    pub fn mount_block_with_boundary(
        &self,
        scope: MacroScope,
        macro_page_id: u64,
        fine_page_ids: Vec<u64>,
        anchor_component: Arc<str>,
        anchor_key: ReplicaKey,
        macro_index: u32,
        published: bool,
        register_boundary: bool,
    ) -> Result<MountOutcome> {
        self.mount_block_with_options(
            scope,
            macro_page_id,
            fine_page_ids,
            anchor_component,
            anchor_key,
            macro_index,
            published,
            register_boundary,
            true,
            0,
        )
    }

    /// Unified macro/sub-macro/partial-tail block mount:
    /// - Complete macro blocks (`is_complete == true`) may publish `:gb:` and
    ///   register in `boundary_index`.
    /// - Incomplete sub-macro or partial-page tail blocks (`is_complete == false`)
    ///   are mounted strictly locally (`published = false`, `boundary_registered = false`)
    ///   with exact `valid_tokens`, zero padding, and zero Redis writes.
    /// - When a new block on `(scope, macro_index)` strictly extends an existing
    ///   incomplete prefix block, the superseded incomplete wrapper is removed
    ///   atomically while keeping every shared fine page's `macro_refcount >= 1`.
    #[allow(clippy::too_many_arguments)]
    pub fn mount_block_with_options(
        &self,
        scope: MacroScope,
        macro_page_id: u64,
        fine_page_ids: Vec<u64>,
        anchor_component: Arc<str>,
        anchor_key: ReplicaKey,
        macro_index: u32,
        published: bool,
        register_boundary: bool,
        is_complete: bool,
        valid_tokens: u32,
    ) -> Result<MountOutcome> {
        if fine_page_ids.is_empty() {
            return Err(DataFlowError::Invalid("macro block requires at least one fine page".into()));
        }
        let effective_published = published && is_complete;
        let effective_register_boundary = register_boundary && is_complete;
        let now = Instant::now();
        let key = MacroBlockKey {
            scope: scope.clone(),
            macro_page_id,
        };
        let mut guard = self.state.write();
        let current_epoch = guard.current_epoch();
        if guard.blocks.contains_key(&key) {
            let old_evict = {
                let existing = guard.blocks.get(&key).unwrap();
                MacroDirectoryState::evict_order_key(existing, existing.indexed_tier)
            };
            let anchor = key.scope.anchor_location.clone();
            if let Some(loc_idx) = guard.evict_index.get_mut(&anchor) {
                loc_idx.order.remove(&old_evict);
            }
            let loc_epoch = guard.evict_index.entry(anchor.clone()).or_default().epoch;
            let mut newly_registered_boundary: Option<(Vec<u64>, u32)> = None;
            let mut newly_completed = false;
            let (macro_generation, new_evict) = {
                let existing = guard.blocks.get_mut(&key).unwrap();
                existing.touched = now;
                existing.record_hit(current_epoch);
                if effective_published && !existing.published {
                    existing.published = true;
                }
                if is_complete && !existing.is_complete {
                    existing.is_complete = true;
                    newly_completed = true;
                }
                if valid_tokens > existing.valid_tokens {
                    existing.valid_tokens = valid_tokens;
                }
                if effective_register_boundary
                    && !existing.boundary_registered
                    && existing.fine_page_ids.contains(&macro_page_id)
                {
                    existing.boundary_registered = true;
                    newly_registered_boundary =
                        Some((existing.fine_page_ids.clone(), existing.macro_index));
                }
                let new_tier = existing.frequency_tier(loc_epoch);
                existing.indexed_tier = new_tier;
                (existing.macro_generation, MacroDirectoryState::evict_order_key(existing, new_tier))
            };
            if let Some(loc_idx) = guard.evict_index.get_mut(&anchor) {
                loc_idx.order.insert(new_evict);
            }
            let ns = scope.namespace();
            let ns_key = (ns.clone(), macro_page_id);
            if let Some((existing_fines, existing_idx)) = newly_registered_boundary {
                guard
                    .boundary_index
                    .entry(ns_key.clone())
                    .and_modify(|(cnt, fines, idx)| {
                        *cnt += 1;
                        if effective_published {
                            *fines = existing_fines.clone();
                            *idx = existing_idx;
                        }
                    })
                    .or_insert_with(|| (1, existing_fines.clone(), existing_idx));
                Self::index_template_fines(
                    &mut guard.fine_to_template_boundaries,
                    &ns,
                    macro_page_id,
                    &existing_fines,
                );
            }
            if newly_completed {
                let ckpts = guard
                    .macro_checkpoints
                    .get(&ns_key)
                    .map(|(pairs, _)| pairs.clone())
                    .unwrap_or_default();
                if !ckpts.is_empty() {
                    if let Some(existing) = guard.blocks.get_mut(&key) {
                        for pair in &ckpts {
                            if !existing.attached_checkpoints.contains(pair) {
                                existing.attached_checkpoints.push(pair.clone());
                            }
                        }
                    }
                    for pair in ckpts {
                        guard
                            .checkpoint_to_macros
                            .entry(pair.clone())
                            .or_default()
                            .insert(key.clone());
                        guard
                            .checkpoint_location_blocks
                            .entry(pair.1.location)
                            .or_insert_with(|| HashSet::with_hasher(ahash::RandomState::default()))
                            .insert(key.clone());
                    }
                }
            }
            return Ok(MountOutcome::AlreadyMounted { macro_generation });
        }
        // Never re-mount an obsolete shorter incomplete prefix wrapper when the
        // same `(scope, macro_index)` already holds a covering longer/complete block
        // (e.g. out-of-order cold mirror mount seeing an older incomplete template).
        if !is_complete {
            let first_fine = fine_page_ids[0];
            let mut covering_key: Option<MacroBlockKey> = None;
            if let Some(parents) = guard
                .fine_to_macros
                .get(&scope)
                .and_then(|inner| inner.get(&first_fine))
            {
                parents.for_each(|other_id| {
                    if covering_key.is_some() || other_id == macro_page_id {
                        return;
                    }
                    let other_key = MacroBlockKey {
                        scope: scope.clone(),
                        macro_page_id: other_id,
                    };
                    if guard.evicting.contains(&other_key) {
                        return;
                    }
                    if let Some(other) = guard.blocks.get(&other_key) {
                        if other.macro_index == macro_index
                            && other.fine_page_ids.len() >= fine_page_ids.len()
                            && other.fine_page_ids.starts_with(&fine_page_ids)
                        {
                            covering_key = Some(other_key);
                        }
                    }
                });
            }
            if let Some(other_key) = covering_key {
                let old_evict = {
                    let existing = guard.blocks.get(&other_key).unwrap();
                    MacroDirectoryState::evict_order_key(existing, existing.indexed_tier)
                };
                let anchor = other_key.scope.anchor_location.clone();
                if let Some(loc_idx) = guard.evict_index.get_mut(&anchor) {
                    loc_idx.order.remove(&old_evict);
                }
                let loc_epoch = guard.evict_index.entry(anchor.clone()).or_default().epoch;
                let (macro_generation, new_evict) = {
                    let existing = guard.blocks.get_mut(&other_key).unwrap();
                    if now > existing.touched {
                        existing.touched = now;
                    }
                    existing.record_hit(current_epoch);
                    let new_tier = existing.frequency_tier(loc_epoch);
                    existing.indexed_tier = new_tier;
                    (existing.macro_generation, MacroDirectoryState::evict_order_key(existing, new_tier))
                };
                if let Some(loc_idx) = guard.evict_index.get_mut(&anchor) {
                    loc_idx.order.insert(new_evict);
                }
                return Ok(MountOutcome::AlreadyMounted { macro_generation });
            }
        }
        guard.next_generation = guard.next_generation.saturating_add(1).max(1);
        let macro_generation = guard.next_generation;
        let storage = scope.anchor_location.storage.clone();
        Self::insert_scope_fines(&mut guard.fine_to_macros, &scope, macro_page_id, &fine_page_ids);
        // Supersede any strictly shorter incomplete prefix wrapper on the exact
        // same `(scope, macro_index)` (e.g. multi-turn growth from 2 pages -> 4 pages
        // or Reverse Decode->Prefill crossing the macro boundary). Because the new
        // block already incremented `fine_to_macros` above, shared prefix fine pages
        // never drop to refcount 0.
        let first_fine = fine_page_ids[0];
        let mut superseded_ids: Vec<u64> = Vec::new();
        if let Some(parents) = guard
            .fine_to_macros
            .get(&scope)
            .and_then(|inner| inner.get(&first_fine))
        {
            parents.for_each(|other_id| {
                if other_id == macro_page_id {
                    return;
                }
                let other_key = MacroBlockKey {
                    scope: scope.clone(),
                    macro_page_id: other_id,
                };
                if guard.evicting.contains(&other_key) {
                    return;
                }
                if let Some(other) = guard.blocks.get(&other_key) {
                    if !other.is_complete
                        && other.macro_index == macro_index
                        && other.fine_page_ids.len() < fine_page_ids.len()
                        && fine_page_ids.starts_with(&other.fine_page_ids)
                    {
                        superseded_ids.push(other_id);
                    }
                }
            });
        }
        for old_id in superseded_ids {
            let old_key = MacroBlockKey {
                scope: scope.clone(),
                macro_page_id: old_id,
            };
            if let Some(old_entry) = guard.blocks.remove(&old_key) {
                guard.unindex_block_evict_and_secondary(&old_entry);
                if let Some(scope_fines) = guard.fine_to_macros.get_mut(&scope) {
                    for &fid in &old_entry.fine_page_ids {
                        if let Some(set) = scope_fines.get_mut(&fid) {
                            let _ = set.remove_became_empty(old_id);
                        }
                    }
                }
                for pair in &old_entry.attached_checkpoints {
                    let empty = if let Some(set) = guard.checkpoint_to_macros.get_mut(pair) {
                        set.remove(&old_key);
                        set.is_empty()
                    } else {
                        false
                    };
                    if empty {
                        guard.checkpoint_to_macros.remove(pair);
                    }
                }
                let old_ns_key = (scope.namespace(), old_id);
                if !guard.ns_boundary_blocks.contains_key(&old_ns_key) {
                    if let Some((old_fines, _, _, _)) =
                        guard.incomplete_block_templates.remove(&old_ns_key)
                    {
                        Self::unindex_template_fines(
                            &mut guard.fine_to_incomplete_templates,
                            &old_ns_key.0,
                            old_id,
                            &old_fines,
                        );
                    }
                }
            }
        }
        let boundary_registered = effective_register_boundary && fine_page_ids.contains(&macro_page_id);
        let ns = scope.namespace();
        let ns_key = (ns.clone(), macro_page_id);
        if boundary_registered {
            guard
                .boundary_index
                .entry(ns_key.clone())
                .and_modify(|(cnt, fines, idx)| {
                    *cnt += 1;
                    if effective_published {
                        *fines = fine_page_ids.clone();
                        *idx = macro_index;
                    }
                })
                .or_insert_with(|| (1, fine_page_ids.clone(), macro_index));
            Self::index_template_fines(
                &mut guard.fine_to_template_boundaries,
                &ns,
                macro_page_id,
                &fine_page_ids,
            );
        }
        let attached_checkpoints = if is_complete {
            guard
                .macro_checkpoints
                .get(&ns_key)
                .map(|(pairs, _)| pairs.clone())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        for pair in &attached_checkpoints {
            guard
                .checkpoint_to_macros
                .entry(pair.clone())
                .or_default()
                .insert(key.clone());
        }
        let mut entry = MacroBlockEntry {
            key: key.clone(),
            fine_page_ids,
            anchor_component,
            anchor_key,
            macro_index,
            macro_generation,
            published: effective_published,
            boundary_registered,
            is_complete,
            valid_tokens,
            touched: now,
            hit_count: 0,
            hit_epoch: current_epoch,
            indexed_tier: 0,
            storage,
            attached_checkpoints,
        };
        guard.index_block_evict_and_secondary(&mut entry);
        guard.blocks.insert(key, entry);
        Ok(MountOutcome::MountedNew { macro_generation })
    }

    /// Current frequency-decay epoch for ordering `MacroBlockEntry::frequency_tier`.
    pub fn current_epoch(&self) -> u64 {
        self.state.read().current_epoch()
    }

    /// Touch all macro blocks referencing `fine_page_id` in `scope` on a cache hit.
    pub fn touch_fine_page(&self, scope: &MacroScope, fine_page_id: u64, now: Instant) {
        self.touch_fine_pages_batch(scope, &[fine_page_id], now);
    }

    /// Batch-refresh macro blocks containing any page in `fine_page_ids` using a
    /// read-lock pre-check + single deduplicated write lock (avoiding per-page
    /// write-lock contention on long-context prefix hits).
    pub fn touch_fine_pages_batch(&self, scope: &MacroScope, fine_page_ids: &[u64], now: Instant) {
        if fine_page_ids.is_empty() {
            return;
        }
        const TOUCH_THROTTLE: std::time::Duration = crate::global_param::limits::RECLAIM_HOTNESS_TOUCH_THROTTLE;
        let mut stale_macros: Vec<u64> = Vec::new();
        {
            let guard = self.state.read();
            let Some(scope_fines) = guard.fine_to_macros.get(scope) else {
                return;
            };
            let mut seen: HashSet<u64, ahash::RandomState> = HashSet::with_hasher(ahash::RandomState::default());
            let mut bkey = MacroBlockKey {
                scope: scope.clone(),
                macro_page_id: 0,
            };
            for &fine_page_id in fine_page_ids {
                let Some(set) = scope_fines.get(&fine_page_id) else {
                    continue;
                };
                set.for_each(|macro_page_id| {
                    if !seen.insert(macro_page_id) {
                        return;
                    }
                    bkey.macro_page_id = macro_page_id;
                    if guard
                        .blocks
                        .get(&bkey)
                        .is_some_and(|entry| now > entry.touched && now.saturating_duration_since(entry.touched) >= TOUCH_THROTTLE)
                    {
                        stale_macros.push(macro_page_id);
                    }
                });
            }
        }
        if stale_macros.is_empty() {
            return;
        }
        let mut guard = self.state.write();
        let mut bkey = MacroBlockKey {
            scope: scope.clone(),
            macro_page_id: 0,
        };
        let anchor = scope.anchor_location.clone();
        for macro_page_id in stale_macros {
            guard.accesses = guard.accesses.saturating_add(1);
            let epoch = guard.current_epoch();
            bkey.macro_page_id = macro_page_id;
            if guard.blocks.contains_key(&bkey) {
                let old_evict = {
                    let entry = guard.blocks.get(&bkey).unwrap();
                    MacroDirectoryState::evict_order_key(entry, entry.indexed_tier)
                };
                if let Some(loc_idx) = guard.evict_index.get_mut(&anchor) {
                    loc_idx.order.remove(&old_evict);
                }
                let loc_epoch = guard.evict_index.entry(anchor.clone()).or_default().epoch;
                let new_evict = {
                    let entry = guard.blocks.get_mut(&bkey).unwrap();
                    if now > entry.touched {
                        entry.touched = now;
                    }
                    entry.record_hit(epoch);
                    let new_tier = entry.frequency_tier(loc_epoch);
                    entry.indexed_tier = new_tier;
                    MacroDirectoryState::evict_order_key(entry, new_tier)
                };
                if let Some(loc_idx) = guard.evict_index.get_mut(&anchor) {
                    loc_idx.order.insert(new_evict);
                }
            }
        }
    }

    /// Return the current `macro_refcount` of `fine_page_id` in `scope`
    /// (`0` for unmounted sub-macro fine pages).
    pub fn fine_page_refcount(&self, scope: &MacroScope, fine_page_id: u64) -> usize {
        self.state
            .read()
            .fine_to_macros
            .get(scope)
            .and_then(|inner| inner.get(&fine_page_id))
            .map_or(0, CompactU64Set::len)
    }

    /// Return all parent `macro_page_id`s currently mounting `fine_page_id` in `scope`.
    pub fn parent_macros(&self, scope: &MacroScope, fine_page_id: u64) -> Vec<u64> {
        self.state
            .read()
            .fine_to_macros
            .get(scope)
            .and_then(|inner| inner.get(&fine_page_id))
            .map(CompactU64Set::to_vec)
            .unwrap_or_default()
    }

    /// Look up one mounted macro block.
    pub fn get_block(&self, scope: &MacroScope, macro_page_id: u64) -> Option<MacroBlockEntry> {
        let key = MacroBlockKey {
            scope: scope.clone(),
            macro_page_id,
        };
        self.state.read().blocks.get(&key).cloned()
    }

    /// Return whether `scope` currently holds a complete, non-evicting macro
    /// block for `macro_page_id` whose exact fine-page sequence matches
    /// `expected_fine_ids` (zero-clone read-lock probe for L1 macro-first matching).
    pub fn has_complete_matching_block(
        &self,
        scope: &MacroScope,
        macro_page_id: u64,
        expected_fine_ids: &[u64],
    ) -> bool {
        let key = MacroBlockKey {
            scope: scope.clone(),
            macro_page_id,
        };
        let guard = self.state.read();
        guard.blocks.get(&key).is_some_and(|entry| {
            entry.is_complete
                && !guard.evicting.contains(&key)
                && entry.fine_page_ids.as_slice() == expected_fine_ids
        })
    }

    /// Return all local `MacroScope`s in `namespace` holding a complete,
    /// non-evicting macro block for `macro_page_id` matching `expected_fine_ids`
    /// (excluding `exclude_anchor` if provided), ordered fastest-medium-first
    /// (`Device < Host < File`).
    pub fn complete_scopes_for_block(
        &self,
        namespace: &MacroNamespace,
        macro_page_id: u64,
        expected_fine_ids: &[u64],
        exclude_anchor: Option<&Location>,
    ) -> Vec<MacroScope> {
        let guard = self.state.read();
        let Some(keys) = guard.ns_boundary_blocks.get(&(namespace.clone(), macro_page_id)) else {
            return Vec::new();
        };
        let mut scopes = Vec::with_capacity(keys.len());
        for bkey in keys {
            if exclude_anchor.is_some_and(|loc| *loc == bkey.scope.anchor_location) {
                continue;
            }
            if let Some(entry) = guard.blocks.get(bkey) {
                if entry.is_complete
                    && !guard.evicting.contains(bkey)
                    && entry.fine_page_ids.as_slice() == expected_fine_ids
                {
                    scopes.push(bkey.scope.clone());
                }
            }
        }
        if scopes.len() > 1 {
            let rank = |loc: &Location| match loc.storage {
                crate::memory::StorageMedium::Device { .. } => 0u8,
                crate::memory::StorageMedium::Host { .. } => 1u8,
                crate::memory::StorageMedium::File { .. } => 2u8,
            };
            scopes.sort_by(|a, b| {
                rank(&a.anchor_location)
                    .cmp(&rank(&b.anchor_location))
                    .then_with(|| a.anchor_location.pool.cmp(&b.anchor_location.pool))
            });
        }
        scopes
    }

    /// Select eviction-ordered macro blocks on `anchor_location` (oldest `touched`
    /// first, breaking ties by higher `macro_index` so chains truncate tail-to-head).
    pub fn eviction_candidates_for_location(&self, anchor_location: &Location) -> Vec<MacroBlockEntry> {
        self.eviction_candidates_for_location_bounded(anchor_location, usize::MAX)
    }

    /// Select up to `limit` coldest evictable macro blocks on `anchor_location`
    /// directly from the per-location ordered eviction index in `O(k)` without
    /// cloning or sorting the remaining `M - k` blocks.
    pub fn eviction_candidates_for_location_bounded(
        &self,
        anchor_location: &Location,
        limit: usize,
    ) -> Vec<MacroBlockEntry> {
        if limit == 0 {
            return Vec::new();
        }
        let needs_sync = {
            let guard = self.state.read();
            let current_epoch = guard.current_epoch();
            guard
                .evict_index
                .get(anchor_location)
                .is_some_and(|loc_idx| loc_idx.epoch != current_epoch)
        };
        if needs_sync {
            self.state.write().sync_location_epoch(anchor_location);
        }
        let guard = self.state.read();
        let Some(loc_idx) = guard.evict_index.get(anchor_location) else {
            return Vec::new();
        };
        let cap = limit.min(loc_idx.order.len());
        let mut entries = Vec::with_capacity(cap);
        for order_key in &loc_idx.order {
            let bkey = MacroBlockKey {
                scope: order_key.scope.clone(),
                macro_page_id: order_key.macro_page_id,
            };
            if guard.evicting.contains(&bkey) {
                continue;
            }
            if let Some(entry) = guard.blocks.get(&bkey) {
                entries.push(entry.clone());
                if entries.len() >= limit {
                    break;
                }
            }
        }
        entries
    }

    /// `O(1)` peek at `(frequency_tier, touched)` of the coldest evictable macro
    /// block on `anchor_location` so reclaim waves compare unmounted sub-macro
    /// fine pages against mounted macro blocks on one unified `(tier, touched)` order.
    pub fn oldest_evictable_macro_meta(&self, anchor_location: &Location) -> Option<(u8, Instant)> {
        let needs_sync = {
            let guard = self.state.read();
            let current_epoch = guard.current_epoch();
            guard
                .evict_index
                .get(anchor_location)
                .is_some_and(|loc_idx| loc_idx.epoch != current_epoch)
        };
        if needs_sync {
            self.state.write().sync_location_epoch(anchor_location);
        }
        let guard = self.state.read();
        let loc_idx = guard.evict_index.get(anchor_location)?;
        for order_key in &loc_idx.order {
            let bkey = MacroBlockKey {
                scope: order_key.scope.clone(),
                macro_page_id: order_key.macro_page_id,
            };
            if !guard.evicting.contains(&bkey) {
                return Some((order_key.tier, order_key.touched));
            }
        }
        None
    }

    /// Return `(releasable_mounted_fines, releasable_full_fines)` for a mounted
    /// macro block `(scope, macro_page_id)`:
    /// - `releasable_mounted_fines`: the subset of `mounted_fine_ids` whose
    ///   `fine_to_macros` refcount in `scope` is `<= 1` (strictly private to this
    ///   macro block, i.e., actually freed by `evict_macro_block`). Shared prefix
    ///   pages retained by another live macro block (`refcount > 1`) stay resident
    ///   on this tier and must not trigger mutual eviction deadlocks across
    ///   overlapping branching macro blocks.
    /// - `releasable_full_fines`: the matching subset of the global `K`-page
    ///   template (`full_block_templates`), preserving pass-through peer DCP/KVP
    ///   pages that are not shared by any other mounted macro block in `scope`.
    pub fn releasable_fines_for_block(
        &self,
        scope: &MacroScope,
        macro_page_id: u64,
        mounted_fine_ids: &[u64],
    ) -> (Vec<u64>, Vec<u64>) {
        let guard = self.state.read();
        let mut releasable_mounted = Vec::with_capacity(mounted_fine_ids.len());
        let mut retained_mounted: HashSet<u64, ahash::RandomState> =
            HashSet::with_hasher(ahash::RandomState::default());
        let mut mounted_set: HashSet<u64, ahash::RandomState> =
            HashSet::with_capacity_and_hasher(mounted_fine_ids.len(), ahash::RandomState::default());
        let scope_fines = guard.fine_to_macros.get(scope);
        for &fine_id in mounted_fine_ids {
            mounted_set.insert(fine_id);
            let solo = scope_fines
                .and_then(|inner| inner.get(&fine_id))
                .is_none_or(|parents| parents.is_solo(macro_page_id));
            if solo {
                releasable_mounted.push(fine_id);
            } else {
                retained_mounted.insert(fine_id);
            }
        }
        let full_slice = guard
            .full_block_templates
            .get(&(scope.namespace(), macro_page_id))
            .map(|(fines, _, _)| fines.as_slice())
            .unwrap_or(mounted_fine_ids);
        if retained_mounted.is_empty() {
            return (releasable_mounted, full_slice.to_vec());
        }
        let ns = scope.namespace();
        let ns_templates = guard.fine_to_template_boundaries.get(&ns);
        let mut releasable_full = Vec::with_capacity(full_slice.len());
        for &fine_id in full_slice {
            if retained_mounted.contains(&fine_id) {
                continue;
            }
            if !mounted_set.contains(&fine_id) {
                let shared_with_other_live_block = ns_templates
                    .and_then(|inner| inner.get(&fine_id))
                    .is_some_and(|boundaries| {
                        boundaries.any(|other| {
                            other != macro_page_id
                                && guard.blocks.contains_key(&MacroBlockKey {
                                    scope: scope.clone(),
                                    macro_page_id: other,
                                })
                        })
                    });
                if shared_with_other_live_block {
                    continue;
                }
            }
            releasable_full.push(fine_id);
        }
        (releasable_mounted, releasable_full)
    }

    /// Reserve `macro_page_id` in `scope` for eviction while keeping its
    /// `fine_to_macros` and `checkpoint_to_macros` refcounts intact across
    /// preflight checks and async Redis withdrawal.
    pub fn begin_evict_block(
        &self,
        scope: &MacroScope,
        macro_page_id: u64,
    ) -> Option<PendingMacroEvict> {
        let key = MacroBlockKey {
            scope: scope.clone(),
            macro_page_id,
        };
        let mut guard = self.state.write();
        if guard.evicting.contains(&key) {
            return None;
        }
        let entry = guard.blocks.get(&key)?.clone();
        let mut releasable_fine_page_ids = Vec::with_capacity(entry.fine_page_ids.len());
        let scope_fines = guard.fine_to_macros.get(scope);
        for &fine_id in &entry.fine_page_ids {
            let solo = scope_fines
                .and_then(|inner| inner.get(&fine_id))
                .is_none_or(|parents| parents.is_solo(macro_page_id));
            if solo {
                releasable_fine_page_ids.push(fine_id);
            }
        }
        let mut releasable_checkpoints = Vec::with_capacity(entry.attached_checkpoints.len());
        for pair in &entry.attached_checkpoints {
            let solo = guard
                .checkpoint_to_macros
                .get(pair)
                .is_none_or(|parents| parents.len() <= 1 && parents.contains(&key));
            if solo {
                releasable_checkpoints.push(pair.clone());
            }
        }
        // Only sibling cyclic DCP stripes sharing the same `(namespace, layout,
        // storage_class, stride)` are coupled to a single published boundary
        // announcement. Independent non-striped DP/redundant replicas on the
        // same MM must never withdraw each other's published Redis entries.
        let entry_stripe = guard
            .target_page_stripes
            .get(&entry.anchor_key)
            .copied()
            .unwrap_or(crate::service::models::PageStripe::FULL);
        let published_siblings = if !entry.published && !entry_stripe.is_full() {
            let ns_key = (scope.namespace(), macro_page_id);
            guard
                .ns_boundary_blocks
                .get(&ns_key)
                .into_iter()
                .flatten()
                .filter_map(|bkey| guard.blocks.get(bkey))
                .filter(|other| {
                    other.published
                        && other.key != key
                        && other.anchor_key.layout == entry.anchor_key.layout
                        && std::mem::discriminant(&other.storage)
                            == std::mem::discriminant(&entry.storage)
                        && guard
                            .target_page_stripes
                            .get(&other.anchor_key)
                            .is_some_and(|other_stripe| {
                                other_stripe.stride == entry_stripe.stride
                                    && other_stripe.first != entry_stripe.first
                            })
                })
                .cloned()
                .collect()
        } else {
            Vec::new()
        };
        guard.evicting.insert(key);
        Some(PendingMacroEvict {
            entry,
            releasable_fine_page_ids,
            releasable_checkpoints,
            published_siblings,
        })
    }

    pub fn abort_evict_block(&self, scope: &MacroScope, macro_page_id: u64) {
        let key = MacroBlockKey {
            scope: scope.clone(),
            macro_page_id,
        };
        self.state.write().evicting.remove(&key);
    }

    pub fn mark_block_unpublished(&self, scope: &MacroScope, macro_page_id: u64) {
        let key = MacroBlockKey {
            scope: scope.clone(),
            macro_page_id,
        };
        if let Some(entry) = self.state.write().blocks.get_mut(&key) {
            entry.published = false;
        }
    }

    /// Re-filter `candidates` to those fine pages still mounted exclusively by
    /// `macro_page_id` in `scope` (protecting any fine page newly shared with a
    /// concurrent sibling macro block during async metadata withdrawal).
    pub fn filter_solo_fine_pages(
        &self,
        scope: &MacroScope,
        macro_page_id: u64,
        candidates: &[u64],
    ) -> Vec<u64> {
        let guard = self.state.read();
        let scope_fines = guard.fine_to_macros.get(scope);
        candidates
            .iter()
            .copied()
            .filter(|&fine_id| {
                scope_fines
                    .and_then(|inner| inner.get(&fine_id))
                    .is_none_or(|parents| parents.is_solo(macro_page_id))
            })
            .collect()
    }

    pub fn commit_evict_block(
        &self,
        scope: &MacroScope,
        macro_page_id: u64,
    ) -> Option<UnmountResult> {
        self.unmount_block(scope, macro_page_id)
    }

    /// Reserve exclusive unmount of a sole incomplete tail block whose boundary
    /// is `fine_page_id` so Tier-1 zero-copy partial-page takeover never leaves
    /// a ghost block in `MacroDirectory`. Returns:
    /// - `Ok(None)` if `fine_page_id` is not mounted in `scope`,
    /// - `Ok(Some(macro_page_id))` if reserved for commit/abort via
    ///   `commit_evict_block` / `abort_evict_block`,
    /// - `Err(Busy)` if `fine_page_id` belongs to a complete block, is shared
    ///   across multiple blocks, is not the tail page, or is already evicting.
    pub fn begin_takeover_incomplete_tail(
        &self,
        scope: &MacroScope,
        fine_page_id: u64,
    ) -> Result<Option<u64>> {
        let mut guard = self.state.write();
        let mut parents = Vec::new();
        if let Some(set) = guard
            .fine_to_macros
            .get(scope)
            .and_then(|inner| inner.get(&fine_page_id))
        {
            set.for_each(|mid| parents.push(mid));
        }
        if parents.is_empty() {
            return Ok(None);
        }
        if parents.len() != 1 || parents[0] != fine_page_id {
            return Err(DataFlowError::Busy(
                "fine page is shared or non-tail inside MacroDirectory".into(),
            ));
        }
        let key = MacroBlockKey {
            scope: scope.clone(),
            macro_page_id: fine_page_id,
        };
        if guard.evicting.contains(&key) {
            return Err(DataFlowError::Busy("macro block is already evicting".into()));
        }
        let Some(entry) = guard.blocks.get(&key) else {
            return Ok(None);
        };
        if entry.is_complete || entry.fine_page_ids.last().copied() != Some(fine_page_id) {
            return Err(DataFlowError::Busy(
                "cannot take over complete or non-tail macro block page".into(),
            ));
        }
        guard.evicting.insert(key);
        Ok(Some(fine_page_id))
    }

    /// Unmount `macro_page_id` from `scope`, decrementing `macro_refcount` on
    /// every constituent fine page and returning strictly those fine pages whose
    /// `macro_refcount` reached `0` (safe to physically free).
    pub fn unmount_block(&self, scope: &MacroScope, macro_page_id: u64) -> Option<UnmountResult> {
        let key = MacroBlockKey {
            scope: scope.clone(),
            macro_page_id,
        };
        let mut guard = self.state.write();
        guard.evicting.remove(&key);
        let entry = guard.blocks.remove(&key)?;
        guard.unindex_block_evict_and_secondary(&entry);
        let ns = scope.namespace();
        let ns_key = (ns.clone(), macro_page_id);
        if entry.boundary_registered {
            let mut removed_boundary_fines: Option<Vec<u64>> = None;
            if let Some((cnt, _, _)) = guard.boundary_index.get_mut(&ns_key) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    if let Some((_, fines, _)) = guard.boundary_index.remove(&ns_key) {
                        removed_boundary_fines = Some(fines);
                    }
                }
            }
            if let Some(fines) = removed_boundary_fines {
                if !guard.full_block_templates.contains_key(&ns_key) {
                    Self::unindex_template_fines(
                        &mut guard.fine_to_template_boundaries,
                        &ns,
                        macro_page_id,
                        &fines,
                    );
                }
            }
        }
        if !guard.ns_boundary_blocks.contains_key(&ns_key) {
            guard.macro_checkpoints.remove(&ns_key);
            if let Some((full_fines, _, _)) = guard.full_block_templates.remove(&ns_key) {
                Self::unindex_template_fines(
                    &mut guard.fine_to_template_boundaries,
                    &ns,
                    macro_page_id,
                    &full_fines,
                );
            }
            if let Some((inc_fines, _, _, _)) = guard.incomplete_block_templates.remove(&ns_key) {
                Self::unindex_template_fines(
                    &mut guard.fine_to_incomplete_templates,
                    &ns,
                    macro_page_id,
                    &inc_fines,
                );
            }
        }
        let mut releasable = Vec::with_capacity(entry.fine_page_ids.len());
        let remove_scope = if let Some(scope_fines) = guard.fine_to_macros.get_mut(scope) {
            for &fine_id in &entry.fine_page_ids {
                let became_empty = if let Some(parents) = scope_fines.get_mut(&fine_id) {
                    parents.remove_became_empty(macro_page_id)
                } else {
                    true
                };
                if became_empty {
                    scope_fines.remove(&fine_id);
                    releasable.push(fine_id);
                }
            }
            scope_fines.is_empty()
        } else {
            releasable.extend_from_slice(&entry.fine_page_ids);
            false
        };
        if remove_scope {
            guard.fine_to_macros.remove(scope);
        }
        let mut releasable_checkpoints = Vec::with_capacity(entry.attached_checkpoints.len());
        for pair in &entry.attached_checkpoints {
            let became_empty = if let Some(parents) = guard.checkpoint_to_macros.get_mut(pair) {
                parents.remove(&key);
                parents.is_empty()
            } else {
                true
            };
            if became_empty {
                guard.checkpoint_to_macros.remove(pair);
                releasable_checkpoints.push(pair.clone());
            }
        }
        Some(UnmountResult {
            entry,
            releasable_fine_page_ids: releasable,
            releasable_checkpoints,
        })
    }

    /// Re-mount a previously unmounted macro block if physical/metadata rollback occurs.
    pub fn restore_block(&self, mut entry: MacroBlockEntry) {
        let mut guard = self.state.write();
        let scope = entry.key.scope.clone();
        let ns = scope.namespace();
        let macro_id = entry.key.macro_page_id;
        let ns_key = (ns.clone(), macro_id);
        Self::insert_scope_fines(&mut guard.fine_to_macros, &scope, macro_id, &entry.fine_page_ids);
        if entry.boundary_registered {
            guard
                .boundary_index
                .entry(ns_key.clone())
                .and_modify(|(cnt, fines, idx)| {
                    *cnt += 1;
                    if entry.published {
                        *fines = entry.fine_page_ids.clone();
                        *idx = entry.macro_index;
                    }
                })
                .or_insert_with(|| (1, entry.fine_page_ids.clone(), entry.macro_index));
            Self::index_template_fines(
                &mut guard.fine_to_template_boundaries,
                &ns,
                macro_id,
                &entry.fine_page_ids,
            );
        }
        for pair in &entry.attached_checkpoints {
            guard
                .checkpoint_to_macros
                .entry(pair.clone())
                .or_default()
                .insert(entry.key.clone());
        }
        if !entry.attached_checkpoints.is_empty() {
            guard.template_clock = guard.template_clock.saturating_add(1).max(1);
            let seq = guard.template_clock;
            let (slot, slot_seq) = guard
                .macro_checkpoints
                .entry(ns_key.clone())
                .or_insert_with(|| (Vec::new(), seq));
            *slot_seq = seq;
            for pair in &entry.attached_checkpoints {
                if !slot.contains(pair) {
                    slot.push(pair.clone());
                }
            }
            guard.checkpoint_lru.push_back((seq, ns_key));
        }
        guard.index_block_evict_and_secondary(&mut entry);
        guard.blocks.insert(entry.key.clone(), entry);
    }

    pub fn block_count(&self) -> usize {
        self.state.read().blocks.len()
    }
}

/// Partition an ordered sequence of fine `page_id`s into complete macro blocks
/// of size `macro_pages` (ignoring the trailing `< macro_pages` sub-macro tail).
/// Each returned entry is `(macro_index, macro_page_id, slice_of_fine_page_ids)`.
pub fn complete_macro_blocks(fine_page_ids: &[u64], macro_pages: usize) -> Vec<(u32, u64, &[u64])> {
    if macro_pages <= 1 || fine_page_ids.len() < macro_pages {
        return Vec::new();
    }
    let count = fine_page_ids.len() / macro_pages;
    let mut out = Vec::with_capacity(count);
    for m in 0..count {
        let start = m * macro_pages;
        let end = start + macro_pages;
        let slice = &fine_page_ids[start..end];
        let macro_page_id = slice[macro_pages - 1];
        out.push((m as u32, macro_page_id, slice));
    }
    out
}

/// Unified partitioning of an ordered sequence of fine `page_id`s into
/// `(macro_index, boundary_or_tail_page_id, slice_of_fine_page_ids, is_complete)`:
/// - Full `macro_pages`-sized chunks whose boundary page is NOT a partial fine
///   page in `local_only_pages` emit `is_complete = true`;
/// - Trailing `< macro_pages` sub-macro chunks AND chunks ending on a partial
///   fine page (`< page_size`, present in `local_only_pages`) emit
///   `is_complete = false` so ALL KV pages (complete macro, sub-macro tail,
///   and partial fine tail) share one unified `MacroDirectory` authority with
///   zero padding and zero Redis writes for incomplete blocks.
pub fn partition_macro_blocks<'a>(
    fine_page_ids: &'a [u64],
    macro_pages: usize,
    local_only_pages: Option<&std::collections::HashSet<u64>>,
) -> Vec<(u32, u64, &'a [u64], bool)> {
    if fine_page_ids.is_empty() {
        return Vec::new();
    }
    let span = macro_pages.max(1);
    let num_chunks = fine_page_ids.len().div_ceil(span);
    let mut out = Vec::with_capacity(num_chunks);
    for (m, slice) in fine_page_ids.chunks(span).enumerate() {
        let last_id = *slice.last().unwrap();
        let tail_is_partial = local_only_pages.is_some_and(|set| set.contains(&last_id));
        let is_complete = span > 1 && slice.len() == span && !tail_is_partial;
        out.push((m as u32, last_id, slice, is_complete));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scope(pool: &str) -> MacroScope {
        MacroScope {
            parameter: "kv_cache".into(),
            revision: "v1".into(),
            schema: "native-paged-v2".into(),
            anchor_location: Location {
                endpoint: "10.0.0.1:41001".into(),
                epoch: 1,
                pool: pool.into(),
                storage: StorageMedium::Device { device: 0 },
            },
        }
    }

    fn anchor_key(pool: &str) -> ReplicaKey {
        ReplicaKey {
            location: scope(pool).anchor_location,
            layout: "tp1".into(),
        }
    }

    #[test]
    fn shared_prefix_refcount_prevents_hole_punching_on_macro_eviction() {
        let dir = MacroDirectory::default();
        let sc = scope("gpu-0");
        let rk = anchor_key("gpu-0");
        // Macro A: [1, 2, 3, 4], Macro B shares prefix [1, 2] and diverges on [5, 6].
        let a_pages = vec![1, 2, 3, 4];
        let b_pages = vec![1, 2, 5, 6];
        assert!(matches!(
            dir.mount_block(sc.clone(), 4, a_pages, "layer.0.k".into(), rk.clone(), 0, true).unwrap(),
            MountOutcome::MountedNew { .. }
        ));
        assert!(matches!(
            dir.mount_block(sc.clone(), 6, b_pages, "layer.0.k".into(), rk, 0, true).unwrap(),
            MountOutcome::MountedNew { .. }
        ));
        assert_eq!(dir.fine_page_refcount(&sc, 1), 2);
        assert_eq!(dir.fine_page_refcount(&sc, 2), 2);
        assert_eq!(dir.fine_page_refcount(&sc, 3), 1);
        assert_eq!(dir.fine_page_refcount(&sc, 5), 1);

        // Unmounting Macro A only releases its private pages [3, 4]; shared [1, 2] stay protected!
        let unmounted_a = dir.unmount_block(&sc, 4).unwrap();
        assert_eq!(unmounted_a.releasable_fine_page_ids, vec![3, 4]);
        assert_eq!(dir.fine_page_refcount(&sc, 1), 1);
        assert_eq!(dir.fine_page_refcount(&sc, 2), 1);

        // Unmounting Macro B now releases [1, 2, 5, 6].
        let unmounted_b = dir.unmount_block(&sc, 6).unwrap();
        assert_eq!(unmounted_b.releasable_fine_page_ids, vec![1, 2, 5, 6]);
        assert_eq!(dir.fine_page_refcount(&sc, 1), 0);
        assert_eq!(dir.block_count(), 0);
    }

    #[test]
    fn complete_macro_blocks_skips_sub_macro_tail() {
        // 10 fine pages with macro_pages=4 => 2 complete blocks ([1..=4] id=4, [5..=8] id=8); tail [9, 10] omitted.
        let ids: Vec<u64> = (1..=10).collect();
        let blocks = complete_macro_blocks(&ids, 4);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0], (0, 4, &[1, 2, 3, 4][..]));
        assert_eq!(blocks[1], (1, 8, &[5, 6, 7, 8][..]));
        // Strictly sub-macro prompt (3 < 4) produces zero blocks to publish.
        assert!(complete_macro_blocks(&ids[..3], 4).is_empty());
    }

    #[test]
    fn component_page_tokens_resolves_macro_count_and_excludes_non_macro_state_components() {
        let dir = MacroDirectory::default();
        let policy = MacroPagePolicy {
            macro_pages: 0,
            macro_page_tokens: 8192,
        };
        let param: Arc<str> = "model:kv_cache".into();
        let rev: Arc<str> = "v1".into();
        let schema: Arc<str> = "native-paged-v2".into();
        let dense_64: Arc<str> = "layer.0.k".into();
        let dense_128: Arc<str> = "layer.1.k".into();
        let linear_state: Arc<str> = "layer.0.mamba_state".into();
        let unregistered: Arc<str> = "checkpoint.0".into();

        dir.register_component_page_tokens(&param, &rev, &schema, &dense_64, 64);
        dir.register_component_page_tokens(&param, &rev, &schema, &dense_128, 128);
        dir.register_component_page_tokens(&param, &rev, &schema, &linear_state, 0);

        assert_eq!(dir.effective_macro_pages_for(policy, &param, &rev, &schema, &dense_64), 128);
        assert_eq!(dir.effective_macro_pages_for(policy, &param, &rev, &schema, &dense_128), 64);
        assert_eq!(dir.effective_macro_pages_for(policy, &param, &rev, &schema, &linear_state), 1);
        assert_eq!(dir.effective_macro_pages_for(policy, &param, &rev, &schema, &unregistered), 1);

        // Explicit page-count policy still honors explicit non-macro opt-out (0).
        let count_policy = MacroPagePolicy::with_macro_pages(64).unwrap();
        assert_eq!(dir.effective_macro_pages_for(count_policy, &param, &rev, &schema, &linear_state), 1);
        assert_eq!(dir.effective_macro_pages_for(count_policy, &param, &rev, &schema, &dense_64), 64);
    }

    #[test]
    fn macro_block_mounts_protects_and_co_evicts_single_boundary_linear_swa_checkpoint() {
        let dir = MacroDirectory::default();
        let kv_loc = Location {
            endpoint: "10.0.0.1:41001".into(),
            epoch: 1,
            pool: "kv.0".into(),
            storage: StorageMedium::Device { device: 0 },
        };
        let ckpt_loc = Location {
            endpoint: "10.0.0.1:41001".into(),
            epoch: 1,
            pool: "ckpt.host".into(),
            storage: StorageMedium::Host { numa: None, pinned: true },
        };
        let kv_rk = ReplicaKey { location: kv_loc.clone(), layout: "tp1".into() };
        let ckpt_rk = ReplicaKey { location: ckpt_loc.clone(), layout: "ckpt".into() };
        let sc = MacroScope {
            parameter: "kv_cache".into(),
            revision: "v1".into(),
            schema: "native-paged-v2".into(),
            anchor_location: kv_loc,
        };
        let ckpt_a = PageIdentity {
            parameter: "kv_cache:checkpoint".into(),
            revision: "v1".into(),
            schema: "ckpt-v1".into(),
            component: "linear_swa".into(),
            page_id: 1004,
        };
        let ckpt_b = PageIdentity {
            parameter: "kv_cache:checkpoint".into(),
            revision: "v1".into(),
            schema: "ckpt-v1".into(),
            component: "linear_swa".into(),
            page_id: 1008,
        };

        // Order 1: Mount macro block A (boundary=4), then attach its 1 boundary checkpoint.
        dir.mount_block(sc.clone(), 4, vec![1, 2, 3, 4], "layer.0.k".into(), kv_rk.clone(), 0, true).unwrap();
        dir.attach_boundary_checkpoint(&sc.namespace(), 4, vec![(ckpt_a.clone(), ckpt_rk.clone())]);
        assert_eq!(dir.checkpoint_refcount(&ckpt_a, &ckpt_rk), 1);

        // Order 2: Checkpoint arrives slightly BEFORE macro block B (boundary=8) mounts.
        dir.attach_boundary_checkpoint(&sc.namespace(), 8, vec![(ckpt_b.clone(), ckpt_rk.clone())]);
        dir.mount_block(sc.clone(), 8, vec![5, 6, 7, 8], "layer.0.k".into(), kv_rk, 1, true).unwrap();
        assert_eq!(dir.checkpoint_refcount(&ckpt_b, &ckpt_rk), 1);

        // Checkpoint pool pressure can locate parent macro blocks via checkpoint location.
        let ckpt_cands = dir.eviction_candidates_for_checkpoint_location(&ckpt_loc);
        assert_eq!(ckpt_cands.len(), 2);

        // Unmounting macro A returns BOTH private dense KV fine pages AND its 1 attached checkpoint!
        let unmounted = dir.unmount_block(&sc, 4).unwrap();
        assert_eq!(unmounted.releasable_fine_page_ids, vec![1, 2, 3, 4]);
        assert_eq!(unmounted.releasable_checkpoints, vec![(ckpt_a.clone(), ckpt_rk.clone())]);
        assert_eq!(dir.checkpoint_refcount(&ckpt_a, &ckpt_rk), 0);
        assert_eq!(dir.checkpoint_refcount(&ckpt_b, &ckpt_rk), 1);
    }

    #[test]
    fn tier_mirror_mount_inherits_boundary_checkpoint_until_last_tier_evicts() {
        let dir = MacroDirectory::default();
        let gpu_loc = Location {
            endpoint: "10.0.0.1:41001".into(),
            epoch: 1,
            pool: "kv.gpu0".into(),
            storage: StorageMedium::Device { device: 0 },
        };
        let host_loc = Location {
            endpoint: "10.0.0.1:41001".into(),
            epoch: 1,
            pool: "kv.host".into(),
            storage: StorageMedium::Host { numa: None, pinned: true },
        };
        let ckpt_loc = Location {
            endpoint: "10.0.0.1:41001".into(),
            epoch: 1,
            pool: "ckpt.host".into(),
            storage: StorageMedium::Host { numa: None, pinned: true },
        };
        let gpu_scope = MacroScope {
            parameter: "kv_cache".into(),
            revision: "v1".into(),
            schema: "native-paged-v2".into(),
            anchor_location: gpu_loc.clone(),
        };
        let host_scope = MacroScope {
            parameter: "kv_cache".into(),
            revision: "v1".into(),
            schema: "native-paged-v2".into(),
            anchor_location: host_loc.clone(),
        };
        let gpu_rk = ReplicaKey { location: gpu_loc, layout: "tp1".into() };
        let host_rk = ReplicaKey { location: host_loc, layout: "tp1".into() };
        let ckpt_rk = ReplicaKey { location: ckpt_loc, layout: "ckpt".into() };
        let ckpt = PageIdentity {
            parameter: "kv_cache:checkpoint".into(),
            revision: "v1".into(),
            schema: "ckpt-v1".into(),
            component: "linear_swa".into(),
            page_id: 2004,
        };

        dir.mount_block(gpu_scope.clone(), 4, vec![1, 2, 3, 4], "layer.0.k".into(), gpu_rk, 0, true).unwrap();
        dir.attach_boundary_checkpoint(&gpu_scope.namespace(), 4, vec![(ckpt.clone(), ckpt_rk.clone())]);
        assert_eq!(dir.checkpoint_refcount(&ckpt, &ckpt_rk), 1);

        // Later tiering copies the macro block to Host and mirror-mounts it.
        dir.mount_block(host_scope.clone(), 4, vec![1, 2, 3, 4], "layer.0.k".into(), host_rk, 0, true).unwrap();
        assert_eq!(dir.checkpoint_refcount(&ckpt, &ckpt_rk), 2);

        // Evicting GPU tier must NOT release the checkpoint while Host still mounts the block.
        let unmounted_gpu = dir.unmount_block(&gpu_scope, 4).unwrap();
        assert!(unmounted_gpu.releasable_checkpoints.is_empty());
        assert_eq!(dir.checkpoint_refcount(&ckpt, &ckpt_rk), 1);

        // Evicting Host tier drops refcount to 0 and releases the checkpoint.
        let unmounted_host = dir.unmount_block(&host_scope, 4).unwrap();
        assert_eq!(unmounted_host.releasable_checkpoints, vec![(ckpt.clone(), ckpt_rk.clone())]);
        assert_eq!(dir.checkpoint_refcount(&ckpt, &ckpt_rk), 0);
    }

    #[test]
    fn token_page_size_for_parameter_is_deterministic_across_mixed_models() {
        let dir = MacroDirectory::default();
        let rev: Arc<str> = "v1".into();
        let schema: Arc<str> = "s".into();
        let comp: Arc<str> = "k".into();
        dir.register_component_page_tokens(&Arc::<str>::from("model_a:kv_cache"), &rev, &schema, &comp, 64);
        dir.register_component_page_tokens(&Arc::<str>::from("model_b:kv_cache"), &rev, &schema, &comp, 128);
        assert_eq!(dir.token_page_size_for_parameter("model_a:kv_cache:checkpoint"), Some(64));
        assert_eq!(dir.token_page_size_for_parameter("model_b:kv_cache:checkpoint"), Some(128));
        assert_eq!(dir.token_page_size_for_parameter("unrelated_model:kv_cache"), None);
    }

    #[test]
    fn rebind_checkpoint_replica_transfers_parent_macro_protection_to_colder_tier() {
        let dir = MacroDirectory::default();
        let gpu_loc = Location {
            endpoint: "10.0.0.1:41001".into(),
            epoch: 1,
            pool: "kv.gpu0".into(),
            storage: StorageMedium::Device { device: 0 },
        };
        let host_ckpt_loc = Location {
            endpoint: "10.0.0.1:41001".into(),
            epoch: 1,
            pool: "ckpt.host".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        let ssd_ckpt_loc = Location {
            endpoint: "10.0.0.1:41001".into(),
            epoch: 1,
            pool: "ckpt.ssd".into(),
            storage: StorageMedium::File { volume: "ssd0".into() },
        };
        let gpu_scope = scope("kv.gpu0");
        let kv_key = ReplicaKey { layout: "full".into(), location: gpu_loc };
        let host_key = ReplicaKey { layout: "ckpt".into(), location: host_ckpt_loc };
        let ssd_key = ReplicaKey { layout: "ckpt".into(), location: ssd_ckpt_loc };
        let ckpt_page = PageIdentity {
            parameter: "ckpt".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: "state".into(),
            page_id: 99,
        };
        dir.mount_block(gpu_scope.clone(), 4, vec![1, 2, 3, 4], "k".into(), kv_key, 0, true).unwrap();
        dir.attach_boundary_checkpoint(&gpu_scope.namespace(), 4, vec![(ckpt_page.clone(), host_key.clone())]);
        assert_eq!(dir.checkpoint_refcount(&ckpt_page, &host_key), 1);
        assert_eq!(dir.checkpoint_refcount(&ckpt_page, &ssd_key), 0);
        assert!(dir.rebind_checkpoint_replica(&ckpt_page, &host_key, &ssd_key));
        assert_eq!(dir.checkpoint_refcount(&ckpt_page, &host_key), 0);
        assert_eq!(dir.checkpoint_refcount(&ckpt_page, &ssd_key), 1);
        assert_eq!(dir.parent_macro_blocks_for_checkpoint(&ckpt_page, &host_key).len(), 0);
        assert_eq!(dir.parent_macro_blocks_for_checkpoint(&ckpt_page, &ssd_key).len(), 1);
        assert_eq!(dir.block_count(), 1);
    }

    #[test]
    fn publish_owner_registration_controls_redundant_replica_directory_publication() {
        let dir = MacroDirectory::default();
        let key0 = ReplicaKey {
            layout: "full".into(),
            location: Location {
                endpoint: "10.0.0.1:41001".into(),
                epoch: 1,
                pool: "kv.gpu0".into(),
                storage: StorageMedium::Device { device: 0 },
            },
        };
        let key1 = ReplicaKey {
            layout: "full".into(),
            location: Location {
                endpoint: "10.0.0.2:41001".into(),
                epoch: 1,
                pool: "kv.gpu0".into(),
                storage: StorageMedium::Device { device: 0 },
            },
        };
        assert!(dir.is_target_publish_owner(&key0));
        assert!(dir.is_target_publish_owner(&key1));
        dir.register_target_publish_owner(&key1, false);
        assert!(dir.is_target_publish_owner(&key0));
        assert!(!dir.is_target_publish_owner(&key1));
        dir.register_target_publish_owner(&key1, true);
        assert!(dir.is_target_publish_owner(&key1));
    }

    #[test]
    fn begin_evict_preserves_refcounts_until_commit_and_aborts_cleanly() {
        let dir = MacroDirectory::default();
        let gpu_loc = Location {
            endpoint: "10.0.0.1:41001".into(),
            epoch: 1,
            pool: "kv.gpu0".into(),
            storage: StorageMedium::Device { device: 0 },
        };
        let ckpt_loc = Location {
            endpoint: "10.0.0.1:41001".into(),
            epoch: 1,
            pool: "ckpt.host".into(),
            storage: StorageMedium::Host { numa: None, pinned: true },
        };
        let scope = MacroScope {
            parameter: "kv".into(),
            revision: "v1".into(),
            schema: "s".into(),
            anchor_location: gpu_loc.clone(),
        };
        let gpu_rk = ReplicaKey { location: gpu_loc.clone(), layout: "tp1".into() };
        let ckpt_rk = ReplicaKey { location: ckpt_loc, layout: "ckpt".into() };
        let ckpt = PageIdentity {
            parameter: "kv:ckpt".into(),
            revision: "v1".into(),
            schema: "s".into(),
            component: "linear".into(),
            page_id: 9004,
        };
        dir.mount_block(scope.clone(), 4, vec![1, 2, 3, 4], "k".into(), gpu_rk, 0, true).unwrap();
        dir.attach_boundary_checkpoint(&scope.namespace(), 4, vec![(ckpt.clone(), ckpt_rk.clone())]);

        let pending = dir.begin_evict_block(&scope, 4).expect("reserve block");
        assert_eq!(pending.releasable_fine_page_ids, vec![1, 2, 3, 4]);
        assert!(dir.begin_evict_block(&scope, 4).is_none(), "double eviction reservation must fail");
        assert!(dir.eviction_candidates_for_location(&gpu_loc).is_empty(), "evicting block hidden from candidates");
        assert_eq!(dir.fine_page_refcount(&scope, 2), 1, "fine refcount must stay live during async withdraw");
        assert_eq!(dir.checkpoint_refcount(&ckpt, &ckpt_rk), 1, "checkpoint refcount must stay live during async withdraw");

        dir.abort_evict_block(&scope, 4);
        assert_eq!(dir.eviction_candidates_for_location(&gpu_loc).len(), 1);
        assert!(dir.begin_evict_block(&scope, 4).is_some());

        let unmounted = dir.commit_evict_block(&scope, 4).expect("commit unmount");
        assert_eq!(unmounted.releasable_fine_page_ids, vec![1, 2, 3, 4]);
        assert_eq!(dir.fine_page_refcount(&scope, 2), 0);
        assert_eq!(dir.checkpoint_refcount(&ckpt, &ckpt_rk), 0);
    }

    #[test]
    fn non_boundary_dcp_stripe_does_not_pollute_boundary_index() {
        let dir = MacroDirectory::default();
        let loc0 = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "dcp0".into(),
            storage: StorageMedium::Device { device: 0 },
        };
        let loc1 = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "dcp1".into(),
            storage: StorageMedium::Device { device: 1 },
        };
        let scope0 = MacroScope { parameter: "kv".into(), revision: "r".into(), schema: "s".into(), anchor_location: loc0.clone() };
        let scope1 = MacroScope { parameter: "kv".into(), revision: "r".into(), schema: "s".into(), anchor_location: loc1.clone() };
        let rk0 = ReplicaKey { location: loc0, layout: "tp1".into() };
        let rk1 = ReplicaKey { location: loc1, layout: "tp1".into() };

        dir.mount_block_with_boundary(scope0.clone(), 12, vec![10, 12], "k".into(), rk0, 0, false, false).unwrap();
        assert!(!dir.is_macro_boundary_id(&scope0.namespace(), 12), "non-boundary DCP0 stripe must not pollute boundary_index");

        dir.mount_block_with_boundary(scope1.clone(), 12, vec![11, 12], "k".into(), rk1, 0, true, true).unwrap();
        assert!(dir.is_macro_boundary_id(&scope1.namespace(), 12));

        let _ = dir.unmount_block(&scope0, 12).unwrap();
        assert!(dir.is_macro_boundary_id(&scope1.namespace(), 12), "unmounting non-boundary stripe must not decrement sibling boundary_index");
    }

    #[test]
    fn frequency_tiered_macro_eviction_prefers_one_shot_cold_scans_over_reused_warm_blocks() {
        let dir = MacroDirectory::default();
        let sc = scope("gpu0");
        let rk = anchor_key("gpu0");
        let t0 = Instant::now();

        // Mount warm block (1..=4) first, hit it once so its frequency tier rises to 1.
        dir.mount_block(sc.clone(), 4, vec![1, 2, 3, 4], "k".into(), rk.clone(), 0, true).unwrap();
        dir.touch_fine_pages_batch(&sc, &[1, 2, 3, 4], t0 + std::time::Duration::from_millis(5));

        // Mount a NEWER one-shot cold block (11..=14) with zero reuse hits (tier 0).
        std::thread::sleep(std::time::Duration::from_millis(2));
        dir.mount_block(sc.clone(), 14, vec![11, 12, 13, 14], "k".into(), rk, 0, true).unwrap();

        let cands = dir.eviction_candidates_for_location(&sc.anchor_location);
        assert_eq!(cands.len(), 2);
        assert_eq!(
            cands[0].key.macro_page_id, 14,
            "one-shot cold macro block (tier 0) must be evicted before older reused warm block (tier >= 1)"
        );
        assert_eq!(cands[1].key.macro_page_id, 4);
        assert!(cands[1].frequency_tier(dir.current_epoch()) >= 1);
        assert_eq!(cands[0].frequency_tier(dir.current_epoch()), 0);
    }

    #[test]
    fn releasable_fines_excludes_shared_prefix_across_overlapping_and_dcp_blocks() {
        let dir = MacroDirectory::default();
        let sc_host = scope("host");
        let rk_host = anchor_key("host");
        dir.mount_block(sc_host.clone(), 4, vec![1, 2, 3, 4], "k".into(), rk_host.clone(), 0, true).unwrap();
        dir.mount_block(sc_host.clone(), 6, vec![1, 2, 5, 6], "k".into(), rk_host, 0, true).unwrap();
        let (rel_m, rel_f) = dir.releasable_fines_for_block(&sc_host, 4, &[1, 2, 3, 4]);
        assert_eq!(rel_m, vec![3, 4]);
        assert_eq!(rel_f, vec![3, 4]);

        let sc_gpu0 = scope("gpu0");
        let rk_gpu0 = anchor_key("gpu0");
        dir.register_full_block_template(&sc_gpu0.namespace(), 13, vec![10, 11, 12, 13], 0);
        dir.register_full_block_template(&sc_gpu0.namespace(), 15, vec![10, 11, 14, 15], 0);
        dir.mount_block_with_boundary(sc_gpu0.clone(), 13, vec![10, 12], "k".into(), rk_gpu0.clone(), 0, false, false).unwrap();
        dir.mount_block_with_boundary(sc_gpu0.clone(), 15, vec![10, 14], "k".into(), rk_gpu0, 0, false, false).unwrap();
        let (dcp_m, dcp_f) = dir.releasable_fines_for_block(&sc_gpu0, 13, &[10, 12]);
        assert_eq!(dcp_m, vec![12]);
        assert_eq!(dcp_f, vec![12, 13]);

        let _ = dir.unmount_block(&sc_gpu0, 15).unwrap();
        let (solo_m, solo_f) = dir.releasable_fines_for_block(&sc_gpu0, 13, &[10, 12]);
        assert_eq!(solo_m, vec![10, 12]);
        assert_eq!(solo_f, vec![10, 11, 12, 13]);
    }

    #[test]
    fn namespace_isolates_co_located_models_sharing_identical_page_ids_and_non_striped_replicas() {
        let dir = MacroDirectory::default();
        let loc_a = Location {
            endpoint: "10.0.0.1:41001".into(),
            epoch: 1,
            pool: "model_a.gpu0".into(),
            storage: StorageMedium::Device { device: 0 },
        };
        let loc_b = Location {
            endpoint: "10.0.0.1:41001".into(),
            epoch: 1,
            pool: "model_b.gpu1".into(),
            storage: StorageMedium::Device { device: 1 },
        };
        let scope_a = MacroScope {
            parameter: "kv_cache".into(),
            revision: "model_a_rev".into(),
            schema: "v1".into(),
            anchor_location: loc_a.clone(),
        };
        let scope_b = MacroScope {
            parameter: "kv_cache".into(),
            revision: "model_b_rev".into(),
            schema: "v1".into(),
            anchor_location: loc_b.clone(),
        };
        let rk_a = ReplicaKey { location: loc_a, layout: "tp1".into() };
        let rk_b = ReplicaKey { location: loc_b, layout: "tp1".into() };
        let ckpt_a = PageIdentity {
            parameter: "kv_cache:ckpt".into(),
            revision: "model_a_rev".into(),
            schema: "ckpt".into(),
            component: "linear".into(),
            page_id: 7004,
        };
        let ckpt_rk = ReplicaKey {
            location: Location {
                endpoint: "10.0.0.1:41001".into(),
                epoch: 1,
                pool: "ckpt.host".into(),
                storage: StorageMedium::Host { numa: None, pinned: true },
            },
            layout: "ckpt".into(),
        };
        dir.mount_block(scope_a.clone(), 4, vec![1, 2, 3, 4], "k".into(), rk_a.clone(), 0, true).unwrap();
        dir.mount_block(scope_b.clone(), 4, vec![1, 2, 3, 4], "k".into(), rk_b.clone(), 0, true).unwrap();
        dir.attach_boundary_checkpoint(&scope_a.namespace(), 4, vec![(ckpt_a.clone(), ckpt_rk.clone())]);
        assert_eq!(dir.checkpoint_refcount(&ckpt_a, &ckpt_rk), 1, "model B must not inherit model A's checkpoint");
        assert!(dir.get_block(&scope_b, 4).unwrap().attached_checkpoints.is_empty());

        // Non-striped independent DP replicas on the same MM must not list each other as published_siblings.
        let loc_dp0 = Location {
            endpoint: "10.0.0.1:41001".into(),
            epoch: 1,
            pool: "dp0.gpu0".into(),
            storage: StorageMedium::Device { device: 0 },
        };
        let loc_dp1 = Location {
            endpoint: "10.0.0.1:41001".into(),
            epoch: 1,
            pool: "dp1.gpu1".into(),
            storage: StorageMedium::Device { device: 1 },
        };
        let scope_dp0 = MacroScope { parameter: "kv_dp".into(), revision: "r".into(), schema: "s".into(), anchor_location: loc_dp0.clone() };
        let scope_dp1 = MacroScope { parameter: "kv_dp".into(), revision: "r".into(), schema: "s".into(), anchor_location: loc_dp1.clone() };
        dir.mount_block(scope_dp0.clone(), 4, vec![1, 2, 3, 4], "k".into(), ReplicaKey { location: loc_dp0, layout: "tp1".into() }, 0, false).unwrap();
        dir.mount_block(scope_dp1.clone(), 4, vec![1, 2, 3, 4], "k".into(), ReplicaKey { location: loc_dp1, layout: "tp1".into() }, 0, true).unwrap();
        let pending = dir.begin_evict_block(&scope_dp0, 4).unwrap();
        assert!(pending.published_siblings.is_empty(), "independent non-striped DP replica must not withdraw sibling Redis entry");
        dir.abort_evict_block(&scope_dp0, 4);
    }

    #[test]
    fn has_complete_local_stripes_distinguishes_single_node_and_multinode_split_dcp() {
        let dir = MacroDirectory::default();
        let mk_rk = |pool: &str, dev: u32| ReplicaKey {
            location: Location {
                endpoint: "10.0.0.1:41001".into(),
                epoch: 1,
                pool: pool.into(),
                storage: StorageMedium::Device { device: dev },
            },
            layout: "kv_full".into(),
        };
        let r0 = mk_rk("dcp0", 0);
        let r1 = mk_rk("dcp1", 1);
        let r2 = mk_rk("dcp2", 2);
        let r3 = mk_rk("dcp3", 3);
        // Simulate 2-node split DCP=4 where this node only holds stripes 0 and 1.
        dir.register_target_page_stripe(&r0, crate::service::models::PageStripe { stride: 4, first: 0 });
        dir.register_target_page_stripe(&r1, crate::service::models::PageStripe { stride: 4, first: 1 });
        assert!(!dir.has_complete_local_stripes_for(&r0));
        assert!(!dir.has_complete_local_stripes_for(&r1));
        // Once stripes 2 and 3 are also registered locally, this node owns complete stripes.
        dir.register_target_page_stripe(&r2, crate::service::models::PageStripe { stride: 4, first: 2 });
        dir.register_target_page_stripe(&r3, crate::service::models::PageStripe { stride: 4, first: 3 });
        assert!(dir.has_complete_local_stripes_for(&r0));
        assert!(dir.has_complete_local_stripes_for(&r3));
    }

    #[test]
    fn record_and_try_assemble_local_stripe_unifies_out_of_order_per_rank_dcp_stripes() {
        let dir = MacroDirectory::default();
        let mk_rk = |pool: &str, dev: u32| ReplicaKey {
            location: Location {
                endpoint: "10.0.0.1:41001".into(),
                epoch: 1,
                pool: pool.into(),
                storage: StorageMedium::Device { device: dev },
            },
            layout: "kv_full".into(),
        };
        let ns = MacroNamespace::new("kv".into(), "r".into(), "s".into());
        let r0 = mk_rk("dcp0", 0);
        let r1 = mk_rk("dcp1", 1);
        assert!(dir
            .record_and_try_assemble_local_stripe(
                &ns,
                "sess-1",
                "k".into(),
                r1.clone(),
                crate::service::models::PageStripe { stride: 2, first: 1 },
                vec![11, 13],
            )
            .is_none());
        let (contiguous, stripes) = dir
            .record_and_try_assemble_local_stripe(
                &ns,
                "sess-1",
                "k".into(),
                r0.clone(),
                crate::service::models::PageStripe { stride: 2, first: 0 },
                vec![10, 12],
            )
            .expect("second stripe must complete unified global sequence");
        assert_eq!(contiguous, vec![10, 11, 12, 13]);
        assert_eq!(stripes.len(), 2);
        assert_eq!(stripes[0].first, 0);
        assert_eq!(stripes[1].first, 1);
        // A divergent later turn reusing the same session_id must reset stale
        // sibling stripes instead of interleaving old and new sequences.
        assert!(dir
            .record_and_try_assemble_local_stripe(
                &ns,
                "sess-1",
                "k".into(),
                r0.clone(),
                crate::service::models::PageStripe { stride: 2, first: 0 },
                vec![100, 102],
            )
            .is_none());
        let (turn2, _) = dir
            .record_and_try_assemble_local_stripe(
                &ns,
                "sess-1",
                "k".into(),
                r1,
                crate::service::models::PageStripe { stride: 2, first: 1 },
                vec![101, 103],
            )
            .expect("second stripe completes divergent turn");
        assert_eq!(turn2, vec![100, 101, 102, 103]);
    }

    #[test]
    fn resolve_kv_namespace_for_checkpoint_never_crosses_model_revisions() {
        let dir = MacroDirectory::default();
        let s: Arc<str> = "s".into();
        let c: Arc<str> = "k".into();
        dir.register_component_page_tokens(&Arc::<str>::from("kv_cache"), &Arc::<str>::from("rev_a"), &s, &c, 64);
        dir.register_component_page_tokens(&Arc::<str>::from("kv_cache"), &Arc::<str>::from("rev_b"), &s, &c, 128);
        let (ns_a, ps_a) = dir
            .resolve_kv_namespace_for_checkpoint("sequence_checkpoint", "rev_a")
            .expect("same revision resolves");
        assert_eq!(ns_a.revision.as_ref(), "rev_a");
        assert_eq!(ps_a, 64);
        let (ns_b, ps_b) = dir
            .resolve_kv_namespace_for_checkpoint("kv_cache:checkpoint", "rev_b")
            .expect("same revision resolves");
        assert_eq!(ns_b.revision.as_ref(), "rev_b");
        assert_eq!(ps_b, 128);
        assert!(
            dir.resolve_kv_namespace_for_checkpoint("kv_cache:checkpoint", "rev_unknown").is_none(),
            "unknown revision must never borrow another model's namespace/page_size"
        );
    }

    #[test]
    fn ordered_evict_index_selects_bounded_victims_in_o_k_and_maintains_secondary_consistency() {
        let dir = MacroDirectory::default();
        let loc = Location {
            endpoint: "10.0.0.1:40000".into(),
            epoch: 1,
            pool: "ssd-0".into(),
            storage: StorageMedium::File {
                volume: "/tmp/ssd0".into(),
            },
        };
        let rk = ReplicaKey {
            layout: "tp1".into(),
            location: loc.clone(),
        };
        let sc = MacroScope {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            anchor_location: loc.clone(),
        };
        // Mount 5,000 macro blocks (simulating large L2/L3 cache).
        for m in 0..5_000u64 {
            let base = m * 4 + 1;
            let fines = vec![base, base + 1, base + 2, base + 3];
            dir.mount_block(sc.clone(), base + 3, fines, "k".into(), rk.clone(), (m % 8) as u32, true)
                .unwrap();
        }
        // Touch the first 100 blocks so their frequency tier rises to 1.
        let future_now = Instant::now() + std::time::Duration::from_secs(1);
        let hot_fines: Vec<u64> = (0..100u64).map(|m| m * 4 + 4).collect();
        dir.touch_fine_pages_batch(&sc, &hot_fines, future_now);

        // Bounded O(k) eviction selection returns the 16 coldest tier-0 blocks without cloning all 5,000.
        let top16 = dir.eviction_candidates_for_location_bounded(&loc, 16);
        assert_eq!(top16.len(), 16);
        assert!(
            top16.iter().all(|e| e.key.macro_page_id > 400),
            "touched tier-1 blocks (4..=400) must not appear in coldest tier-0 victims"
        );
        let oldest = dir.oldest_evictable_macro_meta(&loc).expect("oldest meta");
        assert_eq!(oldest.0, 0);
        assert_eq!(oldest.1, top16[0].touched);

        // Unmount one victim and verify secondary index & evict_index stay consistent.
        let victim_id = top16[0].key.macro_page_id;
        let unmounted = dir.unmount_block(&sc, victim_id).expect("unmount");
        assert_eq!(unmounted.entry.key.macro_page_id, victim_id);
        assert_ne!(
            dir.eviction_candidates_for_location_bounded(&loc, 1)[0].key.macro_page_id,
            victim_id
        );
        // Restore must re-index cleanly back at the front.
        dir.restore_block(unmounted.entry);
        assert_eq!(
            dir.eviction_candidates_for_location_bounded(&loc, 1)[0].key.macro_page_id,
            victim_id
        );
    }

    #[test]
    fn unified_scheme_a_manages_complete_sub_macro_and_partial_tails_with_prefix_supersede() {
        let dir = MacroDirectory::default();
        let loc = Location {
            endpoint: "10.0.0.1:40000".into(),
            epoch: 1,
            pool: "gpu-0".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        let rk = ReplicaKey {
            layout: "tp1".into(),
            location: loc.clone(),
        };
        let sc = MacroScope {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            anchor_location: loc.clone(),
        };
        let ns = sc.namespace();

        // 1. Sub-macro tail [1, 2] (128 tokens) & partial fine page [10, 11] (100 tokens, page 11 partial 36 tokens).
        dir.mount_block_with_options(sc.clone(), 2, vec![1, 2], "k".into(), rk.clone(), 0, true, true, false, 128)
            .unwrap();
        dir.mount_block_with_options(sc.clone(), 11, vec![10, 11], "k".into(), rk.clone(), 0, true, true, false, 100)
            .unwrap();
        let sub_entry = dir.get_block(&sc, 2).expect("sub-macro mounted");
        assert!(!sub_entry.is_complete);
        assert!(!sub_entry.published, "incomplete blocks must never mark published");
        assert!(!sub_entry.boundary_registered);
        assert_eq!(sub_entry.valid_tokens, 128);
        assert!(!dir.is_macro_boundary_id(&ns, 2));
        assert!(!dir.is_macro_boundary_id(&ns, 11));

        // 2. Growing [1, 2] -> complete [1, 2, 3, 4] (256 tokens) atomically supersedes wrapper 2.
        dir.mount_block_with_options(sc.clone(), 4, vec![1, 2, 3, 4], "k".into(), rk.clone(), 0, true, true, true, 256)
            .unwrap();
        assert!(dir.get_block(&sc, 2).is_none(), "superseded incomplete prefix wrapper must be removed");
        let full_entry = dir.get_block(&sc, 4).expect("complete macro mounted");
        assert!(full_entry.is_complete);
        assert!(full_entry.published);
        assert_eq!(full_entry.valid_tokens, 256);
        assert_eq!(dir.fine_page_refcount(&sc, 1), 1);
        assert_eq!(dir.fine_page_refcount(&sc, 2), 1);
        assert!(dir.is_macro_boundary_id(&ns, 4));

        // 3. Partial-tail divergence: [10, 11_partial] -> [10, 12_full, 13_partial] (150 tokens).
        // Shared page 10 has refcount=2; unmounting old [10, 11_partial] frees ONLY 11_partial!
        dir.mount_block_with_options(sc.clone(), 13, vec![10, 12, 13], "k".into(), rk, 0, false, false, false, 150)
            .unwrap();
        assert_eq!(dir.fine_page_refcount(&sc, 10), 2);
        let unmounted = dir.unmount_block(&sc, 11).expect("unmount old partial tail");
        assert_eq!(unmounted.releasable_fine_page_ids, vec![11]);
        assert_eq!(dir.fine_page_refcount(&sc, 10), 1);

        // 4. `partition_macro_blocks` handles complete + partial tail uniformly.
        let mut local_only = HashSet::new();
        local_only.insert(50u64);
        let parts = partition_macro_blocks(&[1, 2, 3, 4, 50], 4, Some(&local_only));
        assert_eq!(parts.len(), 2);
        assert_eq!((parts[0].0, parts[0].1, parts[0].3), (0, 4, true));
        assert_eq!((parts[1].0, parts[1].1, parts[1].3), (1, 50, false));
        // Even a 4-page chunk whose 4th page is partial (< page_size) stays `is_complete = false`.
        let parts_partial4 = partition_macro_blocks(&[1, 2, 3, 50], 4, Some(&local_only));
        assert_eq!(parts_partial4.len(), 1);
        assert!(!parts_partial4[0].3);
    }

    #[test]
    fn stale_incomplete_prefix_does_not_remount_over_covering_block_and_complete_upgrade_registers_boundary() {
        let dir = MacroDirectory::default();
        let loc = Location {
            endpoint: "10.0.0.1:40000".into(),
            epoch: 1,
            pool: "ssd-0".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        let rk = ReplicaKey { layout: "tp1".into(), location: loc.clone() };
        let sc = MacroScope {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            anchor_location: loc,
        };
        let ns = sc.namespace();

        // 1. Mount complete block [1, 2, 3, 4], then attempt out-of-order stale incomplete [1, 2].
        dir.mount_block_with_options(sc.clone(), 4, vec![1, 2, 3, 4], "k".into(), rk.clone(), 0, true, true, true, 256)
            .unwrap();
        let outcome = dir
            .mount_block_with_options(sc.clone(), 2, vec![1, 2], "k".into(), rk.clone(), 0, false, false, false, 128)
            .unwrap();
        assert!(matches!(outcome, MountOutcome::AlreadyMounted { .. }));
        assert!(dir.get_block(&sc, 2).is_none(), "stale incomplete prefix must never remount alongside covering block");
        assert_eq!(dir.fine_page_refcount(&sc, 1), 1);
        assert_eq!(dir.fine_page_refcount(&sc, 2), 1);

        // 2. Mount incomplete block at boundary 24, register a checkpoint, then upgrade same key to complete.
        let ckpt_key = ReplicaKey {
            layout: "tp1".into(),
            location: Location {
                endpoint: "10.0.0.1:40000".into(),
                epoch: 1,
                pool: "ckpt-0".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            },
        };
        let ckpt_page = PageIdentity {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: "linear_state".into(),
            page_id: 900,
        };
        dir.attach_boundary_checkpoint(&ns, 24, vec![(ckpt_page.clone(), ckpt_key.clone())]);
        dir.mount_block_with_options(sc.clone(), 24, vec![21, 22, 23, 24], "k".into(), rk.clone(), 1, false, false, false, 200)
            .unwrap();
        assert!(!dir.is_macro_boundary_id(&ns, 24));
        dir.mount_block_with_options(sc.clone(), 24, vec![21, 22, 23, 24], "k".into(), rk, 1, true, true, true, 256)
            .unwrap();
        let upgraded = dir.get_block(&sc, 24).expect("upgraded block");
        assert!(upgraded.is_complete);
        assert!(upgraded.published);
        assert!(upgraded.boundary_registered);
        assert_eq!(upgraded.attached_checkpoints, vec![(ckpt_page, ckpt_key)]);
        assert!(dir.is_macro_boundary_id(&ns, 24));
    }
}
