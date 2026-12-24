//! Content-addressed shared external KV cache supporting:
//! - Mounted 3FS USRBIO (`driver = "three_fs"`, `hf3fs_fuse_io.h` ABI)
//! - Native DeepSeek 3FS `vnext` KVCache SDK (`driver = "three_fs_kvcache"`)
//! - Standard shared POSIX / local NVMe (`driver = "posix"`)
//!
//! Storage modes & fast paths:
//! - `storage_mode = "object"`: immutable atomic `tmp -> rename` files per page/bundle.
//! - `storage_mode = "segment"`: 4 KiB-aligned append-only preallocated `.dat`
//!   segments + `.idx` manifests to eliminate FDB/filesystem small-file storms.
//! - `direct_device_passthrough = true`: 2-stage async zero-copy path directly
//!   between GPU/NPU HBM and 3FS via dual-registered OS-aligned slabs (releasing
//!   Device `ReplicaLease`s immediately after D2H DMA fence, with strict slab
//!   quarantine on unconfirmed DMA/3FS completion).
//! - 3-level deduplication (request delta -> local bounded `KnownPersistedIndex`
//!   -> pre-D2H batch remote `check`/`exists`) eliminates wasted PCIe/HCCS DMA
//!   and redundant 3FS writes.

use crate::{
    global_param::replicas::{PageIdentity, ReplicaLease},
    memory::{Allocation, Completion, DeviceKind},
    types::{DataFlowError, Result},
    Transport,
};
use parking_lot::{Condvar, Mutex};
use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    os::{fd::AsRawFd, unix::fs::FileExt},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::JoinHandle,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

#[path = "external_kv_slab.rs"]
mod external_kv_slab;
#[path = "external_kv_usrbio.rs"]
mod usrbio;
#[path = "external_kv_3fs_kvcache.rs"]
mod kvcache;
#[path = "external_kv_segment.rs"]
mod segment;

use external_kv_slab::{BackingSlab, PassthroughSlabPool, SlabLease};
use kvcache::{KvCacheBlobKey, KvCacheWriteOutcome, ThreeFsKvCacheDriver};
use segment::{KnownPersistedIndex, SegmentStore};

const MAGIC: &[u8; 8] = b"OMNIKV01";
const BUNDLE_MAGIC: &[u8; 8] = b"OMNIBD01";
const HEADER_LEN: usize = 16;
const SLAB_ALIGN: usize = 4096;

#[inline]
fn align_up_usize(value: usize, align: usize) -> usize {
    let mask = align - 1;
    value.saturating_add(mask) & !mask
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalKvDriver {
    Posix,
    ThreeFs,
    ThreeFsKvCache,
}

/// On-disk layout for POSIX and 3FS USRBIO drivers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalKvStorageMode {
    /// One atomic `tmp -> rename` file per page or multi-component bundle.
    Object,
    /// 4 KiB-aligned append-only preallocated `.dat` segments + `.idx` manifests.
    Segment,
}

fn default_storage_mode() -> ExternalKvStorageMode {
    ExternalKvStorageMode::Object
}

/// Controls when resident pages are asynchronously backed up to external KV.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalKvWritePolicy {
    /// Enqueue every newly published page on dedicated non-blocking worker
    /// threads so in-flight requests can recover after node/process crashes.
    OnPublish,
    /// Only spill pages when evicted from local CPU/SSD tiers.
    OnEvict,
    /// Track newly installed complete pages per request and flush them once in
    /// an asynchronous background batch at normal request/decode completion.
    #[serde(alias = "on_decode_finish")]
    OnRequestFinish,
}

fn default_write_policy() -> ExternalKvWritePolicy {
    ExternalKvWritePolicy::OnPublish
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExternalKvConfig {
    pub root_path: PathBuf,
    #[serde(default)]
    pub sub_path: Option<String>,
    #[serde(default = "default_driver")]
    pub driver: ExternalKvDriver,
    #[serde(default)]
    pub usrbio_library: Option<PathBuf>,
    #[serde(default = "default_usrbio_entries")]
    pub usrbio_entries: usize,
    #[serde(default = "default_usrbio_buffer_bytes")]
    pub usrbio_buffer_bytes: usize,
    #[serde(default = "default_usrbio_timeout_ms")]
    pub usrbio_timeout_ms: u64,
    #[serde(default = "default_write_policy")]
    pub write_policy: ExternalKvWritePolicy,
    #[serde(default = "default_write_workers")]
    pub write_workers: usize,
    #[serde(default = "default_write_queue_capacity")]
    pub write_queue_capacity: usize,
    #[serde(default)]
    pub ttl_secs: Option<u64>,
    #[serde(default)]
    pub max_capacity_bytes: Option<u64>,
    #[serde(default = "default_high_percent")]
    pub high_percent: u8,
    #[serde(default = "default_low_percent")]
    pub low_percent: u8,
    #[serde(default = "default_gc_interval_ms")]
    pub gc_interval_ms: u64,
    #[serde(default = "default_tmp_grace_secs")]
    pub tmp_grace_secs: u64,
    #[serde(default = "default_touch_interval_secs")]
    pub touch_interval_secs: u64,
    #[serde(default)]
    pub sync_data: bool,
    #[serde(default = "default_storage_mode")]
    pub storage_mode: ExternalKvStorageMode,
    #[serde(default = "default_segment_bytes")]
    pub segment_bytes: u64,
    #[serde(default)]
    pub direct_device_passthrough: bool,
    #[serde(default = "default_passthrough_slab_bytes")]
    pub passthrough_slab_bytes: usize,
    #[serde(default = "default_passthrough_slab_count")]
    pub passthrough_slab_count: usize,
    #[serde(default)]
    pub kvcache_library: Option<PathBuf>,
    #[serde(default)]
    pub kvcache_launcher_config: Option<PathBuf>,
    #[serde(default = "default_kvcache_table")]
    pub kvcache_table: String,
    #[serde(default = "default_touch_on_read")]
    pub touch_on_read: bool,
    #[serde(default = "default_dedup_cache_entries")]
    pub dedup_cache_entries: usize,
}

fn default_driver() -> ExternalKvDriver {
    ExternalKvDriver::ThreeFs
}
fn default_high_percent() -> u8 {
    85
}
fn default_low_percent() -> u8 {
    75
}
fn default_gc_interval_ms() -> u64 {
    60_000
}
fn default_tmp_grace_secs() -> u64 {
    300
}
fn default_touch_interval_secs() -> u64 {
    300
}
fn default_usrbio_entries() -> usize {
    64
}
fn default_usrbio_buffer_bytes() -> usize {
    64 * 1024 * 1024
}
fn default_usrbio_timeout_ms() -> u64 {
    10_000
}
fn default_write_workers() -> usize {
    4
}
fn default_write_queue_capacity() -> usize {
    4096
}
fn default_segment_bytes() -> u64 {
    256 * 1024 * 1024
}
fn default_passthrough_slab_bytes() -> usize {
    64 * 1024 * 1024
}
fn default_passthrough_slab_count() -> usize {
    2
}
fn default_kvcache_table() -> String {
    "kvcache".to_owned()
}
fn default_touch_on_read() -> bool {
    true
}
fn default_dedup_cache_entries() -> usize {
    262_144
}

impl ExternalKvConfig {
    pub fn default_for_root(root_path: PathBuf) -> Self {
        Self {
            root_path,
            sub_path: None,
            driver: default_driver(),
            usrbio_library: None,
            usrbio_entries: default_usrbio_entries(),
            usrbio_buffer_bytes: default_usrbio_buffer_bytes(),
            usrbio_timeout_ms: default_usrbio_timeout_ms(),
            write_policy: default_write_policy(),
            write_workers: default_write_workers(),
            write_queue_capacity: default_write_queue_capacity(),
            ttl_secs: None,
            max_capacity_bytes: None,
            high_percent: default_high_percent(),
            low_percent: default_low_percent(),
            gc_interval_ms: default_gc_interval_ms(),
            tmp_grace_secs: default_tmp_grace_secs(),
            touch_interval_secs: default_touch_interval_secs(),
            sync_data: false,
            storage_mode: default_storage_mode(),
            segment_bytes: default_segment_bytes(),
            direct_device_passthrough: false,
            passthrough_slab_bytes: default_passthrough_slab_bytes(),
            passthrough_slab_count: default_passthrough_slab_count(),
            kvcache_library: None,
            kvcache_launcher_config: None,
            kvcache_table: default_kvcache_table(),
            touch_on_read: default_touch_on_read(),
            dedup_cache_entries: default_dedup_cache_entries(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !self.root_path.is_absolute() {
            return Err(DataFlowError::Invalid(
                "external_kv.root_path must be an absolute directory".into(),
            ));
        }
        if let Some(sub) = &self.sub_path {
            validate_sub_path(sub)?;
        }
        if let Some(lib) = &self.usrbio_library {
            if !lib.is_absolute() {
                return Err(DataFlowError::Invalid(
                    "external_kv.usrbio_library must be an absolute path".into(),
                ));
            }
        }
        if self.driver == ExternalKvDriver::ThreeFsKvCache && self.kvcache_library.is_none() {
            return Err(DataFlowError::Invalid(
                "external_kv.kvcache_library is required when driver is three_fs_kvcache".into(),
            ));
        }
        if let Some(lib) = &self.kvcache_library {
            if !lib.is_absolute() {
                return Err(DataFlowError::Invalid(
                    "external_kv.kvcache_library must be an absolute path".into(),
                ));
            }
        }
        if let Some(cfg) = &self.kvcache_launcher_config {
            if !cfg.is_absolute() {
                return Err(DataFlowError::Invalid(
                    "external_kv.kvcache_launcher_config must be an absolute path".into(),
                ));
            }
        }
        if self.kvcache_table.is_empty() || self.kvcache_table.len() > 256 || self.kvcache_table.contains('\0') {
            return Err(DataFlowError::Invalid(
                "external_kv.kvcache_table must have 1..=256 non-NUL characters".into(),
            ));
        }
        if !(1..=1024).contains(&self.usrbio_entries) {
            return Err(DataFlowError::Invalid(
                "external_kv.usrbio_entries must be within 1..=1024".into(),
            ));
        }
        if !(4096..=2 * 1024 * 1024 * 1024).contains(&self.usrbio_buffer_bytes) {
            return Err(DataFlowError::Invalid(
                "external_kv.usrbio_buffer_bytes must be within 4KiB..=2GiB".into(),
            ));
        }
        if !(100..=300_000).contains(&self.usrbio_timeout_ms) {
            return Err(DataFlowError::Invalid(
                "external_kv.usrbio_timeout_ms must be within 100..=300000".into(),
            ));
        }
        if !(1..=64).contains(&self.write_workers) {
            return Err(DataFlowError::Invalid(
                "external_kv.write_workers must be within 1..=64".into(),
            ));
        }
        if !(1..=1_048_576).contains(&self.write_queue_capacity) {
            return Err(DataFlowError::Invalid(
                "external_kv.write_queue_capacity must be within 1..=1048576".into(),
            ));
        }
        if self.ttl_secs == Some(0) {
            return Err(DataFlowError::Invalid(
                "external_kv.ttl_secs must be positive when set".into(),
            ));
        }
        if self.max_capacity_bytes == Some(0) {
            return Err(DataFlowError::Invalid(
                "external_kv.max_capacity_bytes must be positive when set".into(),
            ));
        }
        if self.high_percent > 100 || self.low_percent >= self.high_percent {
            return Err(DataFlowError::Invalid(
                "external_kv watermark requires 0 <= low_percent < high_percent <= 100".into(),
            ));
        }
        if self.gc_interval_ms != 0 && !(100..=86_400_000).contains(&self.gc_interval_ms) {
            return Err(DataFlowError::Invalid(
                "external_kv.gc_interval_ms must be 0 or within 100..=86400000".into(),
            ));
        }
        if !(64 * 1024..=16 * 1024 * 1024 * 1024).contains(&self.segment_bytes) {
            return Err(DataFlowError::Invalid(
                "external_kv.segment_bytes must be within 64KiB..=16GiB".into(),
            ));
        }
        if !(64 * 1024..=2 * 1024 * 1024 * 1024).contains(&self.passthrough_slab_bytes) {
            return Err(DataFlowError::Invalid(
                "external_kv.passthrough_slab_bytes must be within 64KiB..=2GiB".into(),
            ));
        }
        if !(1..=16).contains(&self.passthrough_slab_count) {
            return Err(DataFlowError::Invalid(
                "external_kv.passthrough_slab_count must be within 1..=16".into(),
            ));
        }
        if self.dedup_cache_entries > 16_777_216 {
            return Err(DataFlowError::Invalid(
                "external_kv.dedup_cache_entries must be <= 16777216".into(),
            ));
        }
        Ok(())
    }

    pub fn effective_dir(&self) -> PathBuf {
        match &self.sub_path {
            Some(sub) => self.root_path.join(sub),
            None => self.root_path.clone()}
    }
}

fn validate_sub_path(sub: &str) -> Result<()> {
    if sub.is_empty() || sub.len() > 256 || sub.contains('\0') {
        return Err(DataFlowError::Invalid(
            "external_kv.sub_path must have 1..=256 non-NUL characters".into(),
        ));
    }
    let path = Path::new(sub);
    if path.is_absolute() {
        return Err(DataFlowError::Invalid(
            "external_kv.sub_path must be a relative path".into(),
        ));
    }
    for component in path.components() {
        match component {
            std::path::Component::Normal(_) => {}
            _ => {
                return Err(DataFlowError::Invalid(
                    "external_kv.sub_path cannot contain traversal or root components".into(),
                ));
            }
        }
    }
    Ok(())
}

/// Canonical content-addressed key for an external KV page entry.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ExternalKvKey {
    pub digest: [u8; 32],
    /// 16-byte routing tree root for DeepSeek 3FS `vnext` KVCache chain sharding.
    pub tree_root: [u8; 16],
    /// Sequence/page depth hint for DeepSeek 3FS `vnext` `BlobKey::depth`.
    pub depth: u32,
}

fn derive_tree_root(namespace: &str, parameter: &str, revision: &str, schema: &str) -> [u8; 16] {
    let mut hasher = blake3::Hasher::new();
    for part in [namespace.as_bytes(), parameter.as_bytes(), revision.as_bytes(), schema.as_bytes()] {
        hasher.update(&(part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    let hash = hasher.finalize();
    let mut root = [0u8; 16];
    root.copy_from_slice(&hash.as_bytes()[..16]);
    root
}

impl ExternalKvKey {
    pub fn from_page(namespace: &str, page: &PageIdentity, layout: &str, expected_bytes: usize) -> Self {
        let mut hasher = blake3::Hasher::new();
        for part in [
            namespace.as_bytes(),
            page.parameter.as_bytes(),
            page.revision.as_bytes(),
            page.schema.as_bytes(),
            page.component.as_bytes(),
            layout.as_bytes(),
        ] {
            hasher.update(&(part.len() as u64).to_le_bytes());
            hasher.update(part);
        }
        hasher.update(&page.page_id.to_le_bytes());
        hasher.update(&(expected_bytes as u64).to_le_bytes());
        Self {
            digest: *hasher.finalize().as_bytes(),
            tree_root: derive_tree_root(
                namespace,
                page.parameter.as_ref(),
                page.revision.as_ref(),
                page.schema.as_ref(),
            ),
            depth: (page.page_id & 0xFFFF_FFFF) as u32,
        }
    }

    /// Deterministic key for a multi-component page bundle (e.g. all layers of
    /// one `page_id` written as a single 3FS entry to avoid small-file metadata
    /// pressure on FDB). Components must be passed in canonical sorted order.
    pub fn from_bundle(
        namespace: &str,
        parameter: &str,
        revision: &str,
        schema: &str,
        page_id: u64,
        entries: &[(&str, &str, usize)],
    ) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(BUNDLE_MAGIC);
        for part in [
            namespace.as_bytes(),
            parameter.as_bytes(),
            revision.as_bytes(),
            schema.as_bytes(),
        ] {
            hasher.update(&(part.len() as u64).to_le_bytes());
            hasher.update(part);
        }
        hasher.update(&page_id.to_le_bytes());
        hasher.update(&(entries.len() as u64).to_le_bytes());
        for &(component, layout, bytes) in entries {
            hasher.update(&(component.len() as u64).to_le_bytes());
            hasher.update(component.as_bytes());
            hasher.update(&(layout.len() as u64).to_le_bytes());
            hasher.update(layout.as_bytes());
            hasher.update(&(bytes as u64).to_le_bytes());
        }
        Self {
            digest: *hasher.finalize().as_bytes(),
            tree_root: derive_tree_root(namespace, parameter, revision, schema),
            depth: (page_id & 0xFFFF_FFFF) as u32,
        }
    }

    fn to_kvcache_blob_key(&self) -> KvCacheBlobKey {
        let mut key = [0u8; 16];
        key.copy_from_slice(&self.digest[..16]);
        KvCacheBlobKey {
            key,
            root: self.tree_root,
            depth: self.depth,
        }
    }

    pub fn hex(&self) -> String {
        let mut out = String::with_capacity(64);
        for byte in &self.digest {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "{byte:02x}");
        }
        out
    }

    pub fn bucket_and_name(&self) -> (String, String) {
        let hex = self.hex();
        (hex[0..2].to_owned(), hex)
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct ExternalKvGcReport {
    pub scanned_files: u64,
    pub total_bytes_before: u64,
    pub total_bytes_after: u64,
    pub expired_removed: u64,
    pub capacity_removed: u64,
    pub tmp_removed: u64,
    pub errors: u64}

#[derive(Clone, Debug, Default, Serialize)]
pub struct ExternalKvStats {
    pub reads: u64,
    pub read_hits: u64,
    pub read_misses: u64,
    pub writes: u64,
    pub write_enqueued: u64,
    pub write_dropped: u64,
    pub write_skipped: u64,
    pub write_errors: u64,
    pub read_errors: u64,
    pub usrbio_active: bool,
    pub kvcache_active: bool,
    pub direct_passthrough_active: bool,
    pub dedup_local_skips: u64,
    pub dedup_remote_skips: u64,
    pub direct_writes: u64,
    pub direct_reads: u64,
    pub slabs_quarantined: u64,
}

/// One logical page or multi-component bundle ready for direct GPU/NPU -> Slab -> 3FS
/// background flush.
pub struct DirectWriteBundle {
    pub key: ExternalKvKey,
    pub total_bytes: usize,
    pub leases: Vec<ReplicaLease>,
}

enum WriteTask {
    Payload { key: ExternalKvKey, payload: Vec<u8> },
    Lease { key: ExternalKvKey, lease: ReplicaLease },
    BundleLease { key: ExternalKvKey, total_bytes: usize, leases: Vec<ReplicaLease> },
    DirectBatch { transport: Arc<dyn Transport>, bundles: Vec<DirectWriteBundle> },
}

impl WriteTask {
    fn holds_lease(&self) -> bool {
        matches!(self, Self::Lease { .. } | Self::BundleLease { .. } | Self::DirectBatch { .. })
    }

    fn release_inflight(&self, dedup: &KnownPersistedIndex) {
        match self {
            Self::Payload { key, .. }
            | Self::Lease { key, .. }
            | Self::BundleLease { key, .. } => dedup.finish_inflight(&key.digest, false),
            Self::DirectBatch { bundles, .. } => {
                for bundle in bundles {
                    dedup.finish_inflight(&bundle.key.digest, false);
                }
            }
        }
    }
}

struct QueueState {
    tasks: VecDeque<WriteTask>,
    queued_leases: usize,
    closed: bool}

struct WriteQueue {
    pending: Mutex<QueueState>,
    available: Condvar,
    capacity: usize,
    max_queued_leases: usize}

impl WriteQueue {
    fn new(capacity: usize, max_queued_leases: usize) -> Self {
        Self {
            pending: Mutex::new(QueueState {
                tasks: VecDeque::with_capacity(capacity.min(1024)),
                queued_leases: 0,
                closed: false}),
            available: Condvar::new(),
            capacity,
            max_queued_leases: max_queued_leases.max(1).min(capacity.max(1))}
    }

    fn try_push(&self, task: WriteTask) -> bool {
        let holds_lease = task.holds_lease();
        let mut state = self.pending.lock();
        if state.closed
            || state.tasks.len() >= self.capacity
            || (holds_lease && state.queued_leases >= self.max_queued_leases)
        {
            return false;
        }
        if holds_lease {
            state.queued_leases += 1;
        }
        state.tasks.push_back(task);
        self.available.notify_one();
        true
    }

    fn pop(&self) -> Option<WriteTask> {
        let mut state = self.pending.lock();
        loop {
            if state.closed {
                return None;
            }
            if let Some(task) = state.tasks.pop_front() {
                if task.holds_lease() {
                    state.queued_leases = state.queued_leases.saturating_sub(1);
                }
                return Some(task);
            }
            self.available.wait(&mut state);
        }
    }

    /// Close the queue and discard all unstarted write-behind tasks so daemon
    /// shutdown never blocks draining thousands of queued 3FS writes and
    /// immediately releases any queued `ReplicaLease` pins.
    fn close(&self, dedup: &KnownPersistedIndex) -> usize {
        let drained = {
            let mut state = self.pending.lock();
            state.closed = true;
            state.queued_leases = 0;
            std::mem::take(&mut state.tasks)
        };
        let dropped = drained.len();
        self.available.notify_all();
        for task in &drained {
            task.release_inflight(dedup);
        }
        drop(drained);
        dropped
    }
}

struct InnerStore {
    config: ExternalKvConfig,
    base_dir: PathBuf,
    namespace: String,
    instance_id: String,
    usrbio: Option<usrbio::UsrbioDriver>,
    kvcache: Option<ThreeFsKvCacheDriver>,
    segment: Option<SegmentStore>,
    slab_pool: Option<Arc<PassthroughSlabPool>>,
    dedup: KnownPersistedIndex,
    nonce: AtomicU64,
    reads: AtomicU64,
    read_hits: AtomicU64,
    read_misses: AtomicU64,
    writes: AtomicU64,
    write_enqueued: AtomicU64,
    write_dropped: AtomicU64,
    write_skipped: AtomicU64,
    write_errors: AtomicU64,
    read_errors: AtomicU64,
    dedup_local_skips: AtomicU64,
    dedup_remote_skips: AtomicU64,
    direct_writes: AtomicU64,
    direct_reads: AtomicU64,
}

/// Shared last-level external KV store backed by a mounted 3FS / POSIX directory.
pub struct ExternalKvStore {
    inner: Arc<InnerStore>,
    queue: Arc<WriteQueue>,
    workers: Mutex<Vec<JoinHandle<()>>>,
    stopped: AtomicBool}

impl ExternalKvStore {
    pub fn open(namespace: String, config: ExternalKvConfig) -> Result<Arc<Self>> {
        Self::open_with_device(namespace, config, None)
    }

    pub fn open_with_device(
        namespace: String,
        config: ExternalKvConfig,
        device_target: Option<(DeviceKind, u32)>,
    ) -> Result<Arc<Self>> {
        config.validate()?;
        if namespace.is_empty() {
            return Err(DataFlowError::Invalid(
                "external_kv requires a non-empty namespace".into(),
            ));
        }
        let base_dir = config.effective_dir();
        fs::create_dir_all(&base_dir)?;
        let instance_id = {
            let seed = format!(
                "{}:{}:{}",
                std::process::id(),
                std::env::var("HOSTNAME").unwrap_or_default(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos())
            );
            let digest = blake3::hash(seed.as_bytes());
            let bytes = digest.as_bytes();
            let mut value = 0u64;
            for &b in &bytes[..8] {
                value = (value << 8) | (b as u64);
            }
            format!("{value:016x}")
        };
        let usrbio = match (&config.driver, &config.usrbio_library) {
            (ExternalKvDriver::ThreeFs, Some(library)) => Some(usrbio::UsrbioDriver::open(
                library,
                &base_dir,
                config.usrbio_entries,
                config.usrbio_buffer_bytes,
                config.usrbio_timeout_ms,
            )?),
            _ => None,
        };
        let kvcache = match (&config.driver, &config.kvcache_library) {
            (ExternalKvDriver::ThreeFsKvCache, Some(library)) => Some(ThreeFsKvCacheDriver::open(
                library,
                config.kvcache_launcher_config.as_deref(),
                &config.kvcache_table,
                config.usrbio_timeout_ms,
                config.touch_on_read,
            )?),
            _ => None,
        };
        let segment = if kvcache.is_none() && config.storage_mode == ExternalKvStorageMode::Segment {
            Some(SegmentStore::open(
                &base_dir,
                &instance_id,
                config.segment_bytes,
                config.sync_data,
                config.write_workers,
            )?)
        } else {
            None
        };
        let slab_pool = if config.direct_device_passthrough || kvcache.is_some() {
            let use_shm_tmpfile = usrbio.as_ref().is_some_and(|u| u.supports_wrapped_slabs());
            Some(PassthroughSlabPool::new(
                config.passthrough_slab_count,
                config.passthrough_slab_bytes,
                use_shm_tmpfile,
                device_target,
                |slab| {
                    if let Some(driver) = &kvcache {
                        driver.register_slab(slab)?;
                    } else if let Some(driver) = &usrbio {
                        driver.register_wrapped_slab(slab)?;
                    }
                    Ok(())
                },
            )?)
        } else {
            None
        };
        let worker_count = config.write_workers;
        let queue_capacity = config.write_queue_capacity;
        let dedup_cap = config.dedup_cache_entries;
        let inner = Arc::new(InnerStore {
            config,
            base_dir,
            namespace,
            instance_id,
            usrbio,
            kvcache,
            segment,
            slab_pool,
            dedup: KnownPersistedIndex::new(dedup_cap),
            nonce: AtomicU64::new(1),
            reads: AtomicU64::new(0),
            read_hits: AtomicU64::new(0),
            read_misses: AtomicU64::new(0),
            writes: AtomicU64::new(0),
            write_enqueued: AtomicU64::new(0),
            write_dropped: AtomicU64::new(0),
            write_skipped: AtomicU64::new(0),
            write_errors: AtomicU64::new(0),
            read_errors: AtomicU64::new(0),
            dedup_local_skips: AtomicU64::new(0),
            dedup_remote_skips: AtomicU64::new(0),
            direct_writes: AtomicU64::new(0),
            direct_reads: AtomicU64::new(0),
        });
        let max_queued_leases = worker_count.saturating_mul(32).clamp(64, 512).min(queue_capacity);
        let queue = Arc::new(WriteQueue::new(queue_capacity, max_queued_leases));
        let mut workers = Vec::with_capacity(worker_count);
        for idx in 0..worker_count {
            let worker_inner = inner.clone();
            let worker_queue = queue.clone();
            let handle = std::thread::Builder::new()
                .name(format!("omni-extkv-w{idx}"))
                .spawn(move || {
                    while let Some(task) = worker_queue.pop() {
                        match task {
                            WriteTask::Payload { key, payload } => {
                                let persisted = worker_inner.put_sync(&key, &payload).is_ok();
                                worker_inner.dedup.finish_inflight(&key.digest, persisted);
                            }
                            WriteTask::Lease { key, lease } => {
                                let expected = lease.allocation().bytes;
                                if worker_inner.exists_sync(&key, expected).unwrap_or(false) {
                                    worker_inner.dedup.finish_inflight(&key.digest, true);
                                    worker_inner.dedup_remote_skips.fetch_add(1, Ordering::Relaxed);
                                    worker_inner.write_skipped.fetch_add(1, Ordering::Relaxed);
                                    continue;
                                }
                                match lease.read() {
                                    Ok(payload) => {
                                        let persisted = worker_inner.put_sync(&key, &payload).is_ok();
                                        worker_inner.dedup.finish_inflight(&key.digest, persisted);
                                    }
                                    Err(_) => {
                                        worker_inner.dedup.finish_inflight(&key.digest, false);
                                        worker_inner.write_errors.fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                            }
                            WriteTask::BundleLease { key, total_bytes, leases } => {
                                if worker_inner.exists_sync(&key, total_bytes).unwrap_or(false) {
                                    worker_inner.dedup.finish_inflight(&key.digest, true);
                                    worker_inner.dedup_remote_skips.fetch_add(1, Ordering::Relaxed);
                                    worker_inner.write_skipped.fetch_add(1, Ordering::Relaxed);
                                    continue;
                                }
                                let mut combined = Vec::with_capacity(total_bytes);
                                let mut ok = true;
                                for lease in leases {
                                    match lease.read() {
                                        Ok(bytes) => combined.extend_from_slice(&bytes),
                                        Err(_) => {
                                            worker_inner.write_errors.fetch_add(1, Ordering::Relaxed);
                                            ok = false;
                                            break;
                                        }
                                    }
                                }
                                if ok && combined.len() == total_bytes {
                                    let persisted = worker_inner.put_sync(&key, &combined).is_ok();
                                    worker_inner.dedup.finish_inflight(&key.digest, persisted);
                                } else {
                                    worker_inner.dedup.finish_inflight(&key.digest, false);
                                }
                            }
                            WriteTask::DirectBatch { transport, bundles } => {
                                worker_inner.execute_direct_batch(transport, bundles);
                            }
                        }
                    }
                })
                .map_err(|err| DataFlowError::Transfer(format!("spawn external_kv writer: {err}")))?;
            workers.push(handle);
        }
        Ok(Arc::new(Self {
            inner,
            queue,
            workers: Mutex::new(workers),
            stopped: AtomicBool::new(false),
        }))
    }

    pub fn shutdown(&self) {
        if self.stopped.swap(true, Ordering::AcqRel) {
            return;
        }
        let dropped = self.queue.close(&self.inner.dedup);
        if dropped > 0 {
            self.inner.write_dropped.fetch_add(dropped as u64, Ordering::Relaxed);
        }
        if let Some(pool) = &self.inner.slab_pool {
            pool.close();
        }
        let handles = std::mem::take(&mut *self.workers.lock());
        for handle in handles {
            let _ = handle.join();
        }
    }

    pub fn config(&self) -> &ExternalKvConfig {
        &self.inner.config
    }

    pub fn base_dir(&self) -> &Path {
        &self.inner.base_dir
    }

    pub fn namespace(&self) -> &str {
        &self.inner.namespace
    }

    pub fn key_for(&self, page: &PageIdentity, layout: &str, expected_bytes: usize) -> ExternalKvKey {
        ExternalKvKey::from_page(&self.inner.namespace, page, layout, expected_bytes)
    }

    pub fn bundle_key_for(
        &self,
        parameter: &str,
        revision: &str,
        schema: &str,
        page_id: u64,
        entries: &[(&str, &str, usize)],
    ) -> ExternalKvKey {
        ExternalKvKey::from_bundle(&self.inner.namespace, parameter, revision, schema, page_id, entries)
    }

    pub fn entry_path(&self, key: &ExternalKvKey) -> PathBuf {
        self.inner.entry_path(key)
    }

    pub fn is_known_or_inflight(&self, key: &ExternalKvKey) -> bool {
        self.inner.dedup.is_known_or_inflight(&key.digest)
    }

    pub fn check_and_record_local_skip(&self, key: &ExternalKvKey) -> bool {
        if self.inner.dedup.is_known_or_inflight(&key.digest) {
            self.inner.dedup_local_skips.fetch_add(1, Ordering::Relaxed);
            self.inner.write_skipped.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            false
        }
    }

    pub fn direct_passthrough_active(&self) -> bool {
        self.inner.config.direct_device_passthrough && self.inner.slab_pool.is_some()
    }

    pub fn stats(&self) -> ExternalKvStats {
        ExternalKvStats {
            reads: self.inner.reads.load(Ordering::Relaxed),
            read_hits: self.inner.read_hits.load(Ordering::Relaxed),
            read_misses: self.inner.read_misses.load(Ordering::Relaxed),
            writes: self.inner.writes.load(Ordering::Relaxed),
            write_enqueued: self.inner.write_enqueued.load(Ordering::Relaxed),
            write_dropped: self.inner.write_dropped.load(Ordering::Relaxed),
            write_skipped: self.inner.write_skipped.load(Ordering::Relaxed),
            write_errors: self.inner.write_errors.load(Ordering::Relaxed),
            read_errors: self.inner.read_errors.load(Ordering::Relaxed),
            usrbio_active: self.inner.usrbio.is_some(),
            kvcache_active: self.inner.kvcache.is_some(),
            direct_passthrough_active: self.direct_passthrough_active(),
            dedup_local_skips: self.inner.dedup_local_skips.load(Ordering::Relaxed),
            dedup_remote_skips: self.inner.dedup_remote_skips.load(Ordering::Relaxed),
            direct_writes: self.inner.direct_writes.load(Ordering::Relaxed),
            direct_reads: self.inner.direct_reads.load(Ordering::Relaxed),
            slabs_quarantined: self
                .inner
                .slab_pool
                .as_ref()
                .map_or(0, |pool| pool.quarantined_count()),
        }
    }

    /// Non-blocking O(1) enqueue of a `ReplicaLease` for dedicated background
    /// write-behind. Retains the physical read pin until the write completes.
    pub fn try_enqueue_lease(&self, key: ExternalKvKey, lease: ReplicaLease) -> bool {
        if !self.inner.dedup.try_begin_inflight(key.digest) {
            self.inner.dedup_local_skips.fetch_add(1, Ordering::Relaxed);
            self.inner.write_skipped.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let digest = key.digest;
        if self.queue.try_push(WriteTask::Lease { key, lease }) {
            self.inner.write_enqueued.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            self.inner.dedup.finish_inflight(&digest, false);
            self.inner.write_dropped.fetch_add(1, Ordering::Relaxed);
            false
        }
    }

    /// Non-blocking O(1) enqueue of a multi-component page bundle so all
    /// components of one `page_id` are persisted as a single contiguous file.
    pub fn try_enqueue_bundle_leases(
        &self,
        key: ExternalKvKey,
        total_bytes: usize,
        leases: Vec<ReplicaLease>,
    ) -> bool {
        if !self.inner.dedup.try_begin_inflight(key.digest) {
            self.inner.dedup_local_skips.fetch_add(1, Ordering::Relaxed);
            self.inner.write_skipped.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let digest = key.digest;
        if self.queue.try_push(WriteTask::BundleLease { key, total_bytes, leases }) {
            self.inner.write_enqueued.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            self.inner.dedup.finish_inflight(&digest, false);
            self.inner.write_dropped.fetch_add(1, Ordering::Relaxed);
            false
        }
    }

    /// Non-blocking enqueue for direct 2-stage GPU/NPU -> Slab -> 3FS flush.
    /// Filters Level-1 known/inflight duplicates immediately and drops their
    /// `ReplicaLease`s without touching the queue.
    pub fn try_enqueue_direct_bundles(
        &self,
        transport: Arc<dyn Transport>,
        bundles: Vec<DirectWriteBundle>,
    ) -> usize {
        if bundles.is_empty() {
            return 0;
        }
        let mut filtered = Vec::with_capacity(bundles.len());
        for bundle in bundles {
            if self.inner.dedup.try_begin_inflight(bundle.key.digest) {
                filtered.push(bundle);
            } else {
                self.inner.dedup_local_skips.fetch_add(1, Ordering::Relaxed);
                self.inner.write_skipped.fetch_add(1, Ordering::Relaxed);
            }
        }
        if filtered.is_empty() {
            return 0;
        }
        let workers = self.inner.config.write_workers.max(1);
        let chunk_size = filtered.len().div_ceil(workers).clamp(1, 32);
        let mut enqueued = 0usize;
        let mut remaining = filtered.into_iter();
        loop {
            let chunk: Vec<DirectWriteBundle> = remaining.by_ref().take(chunk_size).collect();
            if chunk.is_empty() {
                break;
            }
            let count = chunk.len();
            let digests: Vec<[u8; 32]> = chunk.iter().map(|b| b.key.digest).collect();
            if self.queue.try_push(WriteTask::DirectBatch {
                transport: Arc::clone(&transport),
                bundles: chunk,
            }) {
                self.inner
                    .write_enqueued
                    .fetch_add(count as u64, Ordering::Relaxed);
                enqueued += count;
            } else {
                for digest in &digests {
                    self.inner.dedup.finish_inflight(digest, false);
                }
                self.inner
                    .write_dropped
                    .fetch_add(count as u64, Ordering::Relaxed);
            }
        }
        enqueued
    }

    /// Non-blocking O(1) enqueue of raw payload bytes for background write-behind.
    pub fn try_put_background(&self, key: ExternalKvKey, payload: Vec<u8>) -> bool {
        if !self.inner.dedup.try_begin_inflight(key.digest) {
            self.inner.dedup_local_skips.fetch_add(1, Ordering::Relaxed);
            self.inner.write_skipped.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let digest = key.digest;
        if self.queue.try_push(WriteTask::Payload { key, payload }) {
            self.inner.write_enqueued.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            self.inner.dedup.finish_inflight(&digest, false);
            self.inner.write_dropped.fetch_add(1, Ordering::Relaxed);
            false
        }
    }

    pub fn exists_sync(&self, key: &ExternalKvKey, expected_bytes: usize) -> Result<bool> {
        self.inner.exists_sync(key, expected_bytes)
    }

    pub async fn exists_batch(
        self: &Arc<Self>,
        keys: Vec<(ExternalKvKey, usize)>,
    ) -> Result<Vec<bool>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let inner = self.inner.clone();
        let promise = omni_native_runtime::io::submit_blocking(move || inner.exists_batch_sync(&keys))
            .map_err(|err| DataFlowError::Transfer(format!("external_kv exists submit failed: {err}")))?;
        promise
            .await
            .ok_or_else(|| DataFlowError::Transfer("external_kv exists task cancelled".into()))?
    }

    pub fn get_sync(&self, key: &ExternalKvKey, expected_bytes: usize) -> Result<Option<Vec<u8>>> {
        self.inner.get_sync(key, expected_bytes)
    }

    pub async fn get_async(
        self: &Arc<Self>,
        key: ExternalKvKey,
        expected_bytes: usize,
    ) -> Result<Option<Vec<u8>>> {
        let inner = self.inner.clone();
        let promise = omni_native_runtime::io::submit_blocking(move || inner.get_sync(&key, expected_bytes))
            .map_err(|err| DataFlowError::Transfer(format!("external_kv read submit failed: {err}")))?;
        promise
            .await
            .ok_or_else(|| DataFlowError::Transfer("external_kv read task cancelled".into()))?
    }

    /// Batch-read multiple entries in one blocking task. When USRBIO is active,
    /// all present files are packed into batched `hf3fs_submit_ios` waves.
    pub async fn get_batch_async(
        self: &Arc<Self>,
        keys: Vec<(ExternalKvKey, usize)>,
    ) -> Result<Vec<Option<Vec<u8>>>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let inner = self.inner.clone();
        let promise = omni_native_runtime::io::submit_blocking(move || inner.get_batch_sync(&keys))
            .map_err(|err| DataFlowError::Transfer(format!("external_kv batch read submit failed: {err}")))?;
        promise
            .await
            .ok_or_else(|| DataFlowError::Transfer("external_kv batch read task cancelled".into()))?
    }

    /// Zero-copy direct restore from 3FS/Segment/Object directly into dual-registered
    /// slabs followed by direct H2D DMA into target GPU/NPU/Host allocations.
    pub async fn restore_bundles_to_allocations_async(
        self: &Arc<Self>,
        transport: Arc<dyn Transport>,
        bundles: Vec<(ExternalKvKey, usize, Vec<(Allocation, usize)>)>,
    ) -> Result<Vec<bool>> {
        if bundles.is_empty() {
            return Ok(Vec::new());
        }
        let Some(slab_pool) = self.inner.slab_pool.clone() else {
            return Err(DataFlowError::Invalid(
                "direct restore requires passthrough slab pool".into(),
            ));
        };
        let slab_cap = slab_pool.slab_bytes();
        let mut overall_hits = vec![false; bundles.len()];
        let mut cursor = 0usize;
        while cursor < bundles.len() {
            let (first_slot, _) = self.inner.slot_geometry_for_read(bundles[cursor].1);
            if first_slot > slab_cap {
                // Single oversized bundle fallback: read via standard buffer path.
                let (ref key, total_bytes, ref members) = bundles[cursor];
                if let Some(payload) = self.get_async(key.clone(), total_bytes).await? {
                    let mut writes = Vec::with_capacity(members.len());
                    let mut off = 0usize;
                    for (alloc, bytes) in members {
                        writes.push((alloc.clone(), payload[off..off + *bytes].to_vec()));
                        off += *bytes;
                    }
                    match transport.clone().write_replicas_async(writes).await {
                        Completion::Complete => overall_hits[cursor] = true,
                        Completion::FailedSafe(msg) => return Err(DataFlowError::Transfer(msg)),
                        Completion::Unavailable(_) => return Err(DataFlowError::Busy("external_kv restore device lane unavailable".into())),
                        Completion::Unknown(msg) => return Err(DataFlowError::Quarantined(msg)),
                    }
                }
                cursor += 1;
                continue;
            }
            let mut wave_end = cursor;
            let mut used = 0usize;
            let mut wave_specs: Vec<(usize, ExternalKvKey, usize, usize, usize, usize)> = Vec::new();
            while wave_end < bundles.len() {
                let (slot_bytes, data_off) = self.inner.slot_geometry_for_read(bundles[wave_end].1);
                if used + slot_bytes > slab_cap {
                    break;
                }
                wave_specs.push((
                    wave_end,
                    bundles[wave_end].0.clone(),
                    used,
                    slot_bytes,
                    data_off,
                    bundles[wave_end].1,
                ));
                used += slot_bytes;
                wave_end += 1;
            }
            let inner = self.inner.clone();
            let pool_for_read = slab_pool.clone();
            let read_specs: Vec<(ExternalKvKey, usize, usize, usize, usize)> = wave_specs
                .iter()
                .map(|(_, key, slot_off, slot_bytes, data_off, data_len)| {
                    (key.clone(), *slot_off, *slot_bytes, *data_off, *data_len)
                })
                .collect();
            let promise = omni_native_runtime::io::submit_blocking(move || {
                let Some(mut slab_lease) = pool_for_read.checkout_blocking() else {
                    return Err(DataFlowError::Transfer(
                        "external_kv passthrough slab pool closed or exhausted".into(),
                    ));
                };
                match inner.read_wave_into_slab(slab_lease.slab_mut(), &read_specs) {
                    Ok(hits) => Ok((slab_lease, hits)),
                    Err(err) => {
                        if matches!(err, DataFlowError::Quarantined(_)) {
                            slab_lease.quarantine();
                        }
                        Err(err)
                    }
                }
            })
            .map_err(|err| DataFlowError::Transfer(format!("external_kv direct read submit: {err}")))?;
            let (slab_lease, wave_hits): (SlabLease, Vec<bool>) = promise
                .await
                .ok_or_else(|| DataFlowError::Transfer("external_kv direct read cancelled".into()))??;
            let mut targets: Vec<(Allocation, usize, usize)> = Vec::new();
            let mut hit_bundle_indices = Vec::new();
            for ((orig_idx, _, slot_off, _, data_off, _), hit) in wave_specs.iter().zip(wave_hits) {
                if !hit {
                    continue;
                }
                hit_bundle_indices.push(*orig_idx);
                let mut rel = *slot_off + *data_off;
                for (alloc, bytes) in &bundles[*orig_idx].2 {
                    targets.push((alloc.clone(), rel, *bytes));
                    rel += *bytes;
                }
            }
            if !targets.is_empty() {
                let base = slab_lease.slab().base_addr();
                let cap = slab_lease.slab().capacity();
                let device_registered = slab_lease.slab().device_registered();
                let completion = unsafe {
                    transport
                        .clone()
                        .write_host_buf_to_replicas_async(targets, base, cap, device_registered)
                        .await
                };
                match completion {
                    Completion::Complete => {
                        for idx in hit_bundle_indices {
                            overall_hits[idx] = true;
                            self.inner.direct_reads.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    Completion::FailedSafe(msg) => {
                        drop(slab_lease);
                        return Err(DataFlowError::Transfer(msg));
                    }
                    Completion::Unavailable(_) => {
                        drop(slab_lease);
                        return Err(DataFlowError::Busy("external_kv direct restore device lane unavailable".into()));
                    }
                    Completion::Unknown(msg) => {
                        slab_lease.quarantine();
                        return Err(DataFlowError::Quarantined(msg));
                    }
                }
            }
            drop(slab_lease);
            cursor = wave_end;
        }
        Ok(overall_hits)
    }
    pub fn put_sync(&self, key: &ExternalKvKey, payload: &[u8]) -> Result<bool> {
        self.inner.put_sync(key, payload)
    }

    pub async fn put_async(self: &Arc<Self>, key: ExternalKvKey, payload: Vec<u8>) -> Result<bool> {
        let inner = self.inner.clone();
        let promise = omni_native_runtime::io::submit_blocking(move || inner.put_sync(&key, &payload))
            .map_err(|err| DataFlowError::Transfer(format!("external_kv write submit failed: {err}")))?;
        promise
            .await
            .ok_or_else(|| DataFlowError::Transfer("external_kv write task cancelled".into()))?
    }

    pub fn run_gc_pass(&self) -> Result<ExternalKvGcReport> {
        self.inner.run_gc_pass()
    }

    pub async fn run_gc_pass_async(self: &Arc<Self>) -> Result<ExternalKvGcReport> {
        let inner = self.inner.clone();
        let promise = omni_native_runtime::io::submit_blocking(move || inner.run_gc_pass())
            .map_err(|err| DataFlowError::Transfer(format!("external_kv gc submit failed: {err}")))?;
        promise
            .await
            .ok_or_else(|| DataFlowError::Transfer("external_kv gc task cancelled".into()))?
    }
}

impl Drop for ExternalKvStore {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl InnerStore {
    fn entry_path(&self, key: &ExternalKvKey) -> PathBuf {
        let (bucket, name) = key.bucket_and_name();
        self.base_dir.join(bucket).join(format!("{name}.kv"))
    }

    fn parse_hex_digest(stem: &str) -> Option<[u8; 32]> {
        let bytes = stem.as_bytes();
        if bytes.len() != 64 {
            return None;
        }
        let mut out = [0u8; 32];
        for idx in 0..32 {
            let hi = (bytes[idx * 2] as char).to_digit(16)?;
            let lo = (bytes[idx * 2 + 1] as char).to_digit(16)?;
            out[idx] = ((hi << 4) | lo) as u8;
        }
        Some(out)
    }

    /// Returns `(total_slot_bytes_in_slab, payload_offset_within_slot)`.
    fn slot_geometry_for_write(&self, data_bytes: usize) -> (usize, usize) {
        if let Some(driver) = &self.kvcache {
            return (driver.required_buf_len(data_bytes), 0);
        }
        if self.segment.is_some() {
            return (align_up_usize(data_bytes.max(1), SLAB_ALIGN), 0);
        }
        // Object mode reserves HEADER_LEN bytes at the front of the 4 KiB-aligned
        // slab slot so USRBIO `try_direct_slab_io` writes header + payload with zero copy.
        (align_up_usize(HEADER_LEN + data_bytes, SLAB_ALIGN), HEADER_LEN)
    }

    fn slot_geometry_for_read(&self, data_bytes: usize) -> (usize, usize) {
        self.slot_geometry_for_write(data_bytes)
    }

    /// 2-stage async zero-copy background flush:
    /// Stage 0: Level-2 remote batch check BEFORE any GPU/NPU D2H DMA.
    /// Stage 1: GPU/NPU -> Dual-Registered Slab DMA, then IMMEDIATELY release Device `ReplicaLease`s.
    /// Stage 2: Zero-copy Slab -> 3FS KVCache / Segment / Object write.
    fn execute_direct_batch(&self, transport: Arc<dyn Transport>, bundles: Vec<DirectWriteBundle>) {
        if bundles.is_empty() {
            return;
        }
        let check_queries: Vec<(ExternalKvKey, usize)> = bundles
            .iter()
            .map(|b| (b.key.clone(), b.total_bytes))
            .collect();
        let remote_present = self
            .exists_batch_sync(&check_queries)
            .unwrap_or_else(|_| vec![false; bundles.len()]);
        let mut pending: Vec<DirectWriteBundle> = Vec::with_capacity(bundles.len());
        for (bundle, present) in bundles.into_iter().zip(remote_present) {
            if present {
                self.dedup.finish_inflight(&bundle.key.digest, true);
                self.dedup_remote_skips.fetch_add(1, Ordering::Relaxed);
                self.write_skipped.fetch_add(1, Ordering::Relaxed);
            } else {
                pending.push(bundle);
            }
        }
        if pending.is_empty() {
            return;
        }
        let Some(slab_pool) = &self.slab_pool else {
            for bundle in pending {
                let mut combined = Vec::with_capacity(bundle.total_bytes);
                let mut ok = true;
                for lease in bundle.leases {
                    match lease.read() {
                        Ok(bytes) => combined.extend_from_slice(&bytes),
                        Err(_) => {
                            self.write_errors.fetch_add(1, Ordering::Relaxed);
                            ok = false;
                            break;
                        }
                    }
                }
                let persisted = ok
                    && combined.len() == bundle.total_bytes
                    && self.put_sync(&bundle.key, &combined).is_ok();
                self.dedup.finish_inflight(&bundle.key.digest, persisted);
            }
            return;
        };

        let slab_cap = slab_pool.slab_bytes();
        let mut pending_iter = pending.into_iter().peekable();
        let mut wave: Vec<(DirectWriteBundle, usize, usize, usize)> = Vec::new();
        let mut used = 0usize;

        loop {
            while let Some(next) = pending_iter.peek() {
                let (slot_bytes, data_off) = self.slot_geometry_for_write(next.total_bytes);
                if slot_bytes > slab_cap {
                    if !wave.is_empty() {
                        break;
                    }
                    let oversized = pending_iter.next().unwrap();
                    let mut combined = Vec::with_capacity(oversized.total_bytes);
                    let mut ok = true;
                    for lease in oversized.leases {
                        match lease.read() {
                            Ok(bytes) => combined.extend_from_slice(&bytes),
                            Err(_) => {
                                self.write_errors.fetch_add(1, Ordering::Relaxed);
                                ok = false;
                                break;
                            }
                        }
                    }
                    let persisted = ok
                        && combined.len() == oversized.total_bytes
                        && self.put_sync(&oversized.key, &combined).is_ok();
                    self.dedup.finish_inflight(&oversized.key.digest, persisted);
                    continue;
                }
                if used + slot_bytes > slab_cap {
                    break;
                }
                let bundle = pending_iter.next().unwrap();
                wave.push((bundle, used, slot_bytes, data_off));
                used += slot_bytes;
            }
            if wave.is_empty() {
                break;
            }
            let Some(mut slab_lease) = slab_pool.checkout_blocking() else {
                for (b, _, _, _) in wave.drain(..) {
                    self.dedup.finish_inflight(&b.key.digest, false);
                }
                for b in pending_iter {
                    self.dedup.finish_inflight(&b.key.digest, false);
                }
                return;
            };

            // Stage 1: GPU/NPU -> dual-registered slab D2H DMA.
            let mut sources: Vec<(Allocation, usize, usize)> = Vec::new();
            for (bundle, slot_off, _, data_off) in &wave {
                let mut rel = *slot_off + *data_off;
                for lease in &bundle.leases {
                    let len = lease.allocation().bytes;
                    sources.push((lease.allocation().clone(), rel, len));
                    rel += len;
                }
            }
            let base = slab_lease.slab().base_addr();
            let cap = slab_lease.slab().capacity();
            let device_registered = slab_lease.slab().device_registered();
            let completion = omni_native_runtime::task::block_on(unsafe {
                transport
                    .clone()
                    .read_replicas_to_host_buf_async(sources, base, cap, device_registered)
            });
            match completion {
                Completion::Complete => {}
                Completion::FailedSafe(_) | Completion::Unavailable(_) => {
                    self.write_errors
                        .fetch_add(wave.len() as u64, Ordering::Relaxed);
                    for (b, _, _, _) in wave.drain(..) {
                        self.dedup.finish_inflight(&b.key.digest, false);
                    }
                    used = 0;
                    continue;
                }
                Completion::Unknown(_) => {
                    slab_lease.quarantine();
                    self.write_errors
                        .fetch_add(wave.len() as u64, Ordering::Relaxed);
                    for (b, _, _, _) in wave.drain(..) {
                        self.dedup.finish_inflight(&b.key.digest, false);
                    }
                    for b in pending_iter {
                        self.dedup.finish_inflight(&b.key.digest, false);
                    }
                    return;
                }
            }

            // Immediately release all GPU/NPU Device `ReplicaLease`s once D2H DMA
            // completes, BEFORE issuing slower network/NVMe 3FS writes.
            let mut write_meta: Vec<(ExternalKvKey, usize, usize, usize)> =
                Vec::with_capacity(wave.len());
            for (bundle, slot_off, slot_bytes, _) in wave.drain(..) {
                write_meta.push((bundle.key, slot_off, slot_bytes, bundle.total_bytes));
                drop(bundle.leases);
            }
            used = 0;

            // Stage 2: Zero-copy Slab -> 3FS write.
            if let Some(driver) = &self.kvcache {
                let kv_entries: Vec<(KvCacheBlobKey, usize, usize, usize)> = write_meta
                    .iter()
                    .map(|(key, slot_off, slot_bytes, data_len)| {
                        (key.to_kvcache_blob_key(), *slot_off, *slot_bytes, *data_len)
                    })
                    .collect();
                match driver.write_from_slab(slab_lease.slab(), &kv_entries) {
                    Ok(outcomes) => {
                        for ((key, _, _, _), outcome) in write_meta.iter().zip(outcomes) {
                            match outcome {
                                KvCacheWriteOutcome::Written => {
                                    self.dedup.finish_inflight(&key.digest, true);
                                    self.writes.fetch_add(1, Ordering::Relaxed);
                                    self.direct_writes.fetch_add(1, Ordering::Relaxed);
                                }
                                KvCacheWriteOutcome::AlreadyExists => {
                                    self.dedup.finish_inflight(&key.digest, true);
                                    self.dedup_remote_skips.fetch_add(1, Ordering::Relaxed);
                                    self.write_skipped.fetch_add(1, Ordering::Relaxed);
                                }
                                KvCacheWriteOutcome::Failed => {
                                    self.dedup.finish_inflight(&key.digest, false);
                                    self.write_errors.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                    }
                    Err(err) => {
                        let quarantined = matches!(err, DataFlowError::Quarantined(_));
                        self.write_errors
                            .fetch_add(write_meta.len() as u64, Ordering::Relaxed);
                        for (key, _, _, _) in &write_meta {
                            self.dedup.finish_inflight(&key.digest, false);
                        }
                        if quarantined {
                            slab_lease.quarantine();
                            for b in pending_iter {
                                self.dedup.finish_inflight(&b.key.digest, false);
                            }
                            return;
                        }
                    }
                }
            } else if let Some(seg) = &self.segment {
                let seg_entries: Vec<([u8; 32], usize, usize)> = write_meta
                    .iter()
                    .map(|(key, slot_off, _, data_len)| (key.digest, *slot_off, *data_len))
                    .collect();
                match seg.put_batch_from_slab(slab_lease.slab(), &seg_entries, self.usrbio.as_ref())
                {
                    Ok(flags) => {
                        for ((key, _, _, _), ok) in write_meta.iter().zip(flags) {
                            self.dedup.finish_inflight(&key.digest, ok);
                            if ok {
                                self.writes.fetch_add(1, Ordering::Relaxed);
                                self.direct_writes.fetch_add(1, Ordering::Relaxed);
                            } else {
                                self.write_errors.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                    Err(err) => {
                        let quarantined = matches!(err, DataFlowError::Quarantined(_));
                        self.write_errors
                            .fetch_add(write_meta.len() as u64, Ordering::Relaxed);
                        for (key, _, _, _) in &write_meta {
                            self.dedup.finish_inflight(&key.digest, false);
                        }
                        if quarantined {
                            slab_lease.quarantine();
                            for b in pending_iter {
                                self.dedup.finish_inflight(&b.key.digest, false);
                            }
                            return;
                        }
                    }
                }
            } else {
                // Object mode: write 16B OMNIKV01 header in place before payload and
                // stream directly from slab to tmp->rename file.
                let mut aborted_quarantine = false;
                for idx in 0..write_meta.len() {
                    let (ref key, slot_off, _, data_len) = write_meta[idx];
                    {
                        let slab_mut = slab_lease.slab_mut();
                        let cap = slab_mut.capacity();
                        let buf = slab_mut.as_mut_slice(cap);
                        buf[slot_off..slot_off + 8].copy_from_slice(MAGIC);
                        buf[slot_off + 8..slot_off + HEADER_LEN]
                            .copy_from_slice(&(data_len as u64).to_le_bytes());
                    }
                    match self.put_object_from_slab(slab_lease.slab(), key, slot_off, data_len) {
                        Ok(written) => {
                            self.dedup.finish_inflight(&key.digest, true);
                            if written {
                                self.direct_writes.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        Err(err) => {
                            self.dedup.finish_inflight(&key.digest, false);
                            if matches!(err, DataFlowError::Quarantined(_)) {
                                for (rem_key, _, _, _) in &write_meta[idx + 1..] {
                                    self.dedup.finish_inflight(&rem_key.digest, false);
                                }
                                slab_lease.quarantine();
                                aborted_quarantine = true;
                                break;
                            }
                        }
                    }
                }
                if aborted_quarantine {
                    for b in pending_iter {
                        self.dedup.finish_inflight(&b.key.digest, false);
                    }
                    return;
                }
            }
        }
    }

    fn put_object_from_slab(
        &self,
        slab: &BackingSlab,
        key: &ExternalKvKey,
        slot_off: usize,
        payload_len: usize,
    ) -> Result<bool> {
        let total_len = HEADER_LEN + payload_len;
        let (bucket, name) = key.bucket_and_name();
        let bucket_dir = self.base_dir.join(bucket);
        let final_path = bucket_dir.join(format!("{name}.kv"));
        if let Ok(meta) = fs::metadata(&final_path) {
            if meta.is_file() && meta.len() == total_len as u64 {
                let fresh = meta
                    .modified()
                    .map_or(true, |modified| !self.is_expired(modified, SystemTime::now()));
                if fresh {
                    self.write_skipped.fetch_add(1, Ordering::Relaxed);
                    return Ok(false);
                }
            }
        }
        fs::create_dir_all(&bucket_dir)?;
        let seq = self.nonce.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let tmp_path = bucket_dir.join(format!("{name}.{}.{pid}.{seq}.{nanos}.tmp", self.instance_id));
        let write_result = (|| -> Result<()> {
            let mut file = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            if let Some(driver) = &self.usrbio {
                file.set_len(total_len as u64)?;
                let reg = driver.register_file(file)?;
                let direct_done = driver.try_direct_slab_io(
                    slab,
                    false,
                    &[(reg.raw_fd(), 0, slot_off, total_len)],
                )?;
                if !direct_done {
                    let slice = &slab.as_slice(slab.capacity())[slot_off..slot_off + total_len];
                    driver.write_all_registered(reg.raw_fd(), 0, slice)?;
                }
                if self.config.sync_data {
                    reg.file.sync_data()?;
                }
                drop(reg);
            } else {
                let slice = &slab.as_slice(slab.capacity())[slot_off..slot_off + total_len];
                file.write_all(slice)?;
                if self.config.sync_data {
                    file.sync_data()?;
                }
                drop(file);
            }
            fs::rename(&tmp_path, &final_path)?;
            Ok(())
        })();
        match write_result {
            Ok(()) => {
                self.writes.fetch_add(1, Ordering::Relaxed);
                Ok(true)
            }
            Err(err) => {
                let _ = fs::remove_file(&tmp_path);
                self.write_errors.fetch_add(1, Ordering::Relaxed);
                Err(err)
            }
        }
    }

    /// Read a wave of bundles directly from 3FS / Segment / Object into `slab`.
    fn read_wave_into_slab(
        &self,
        slab: &mut BackingSlab,
        specs: &[(ExternalKvKey, usize, usize, usize, usize)], // (key, slot_off, slot_bytes, data_off, data_len)
    ) -> Result<Vec<bool>> {
        if specs.is_empty() {
            return Ok(Vec::new());
        }
        self.reads.fetch_add(specs.len() as u64, Ordering::Relaxed);
        if let Some(driver) = &self.kvcache {
            let entries: Vec<(KvCacheBlobKey, usize, usize, usize)> = specs
                .iter()
                .map(|(k, slot_off, slot_bytes, _, data_len)| {
                    (k.to_kvcache_blob_key(), *slot_off, *slot_bytes, *data_len)
                })
                .collect();
            let hits = driver.read_into_slab(slab, &entries)?;
            for ((key, _, _, _, _), &hit) in specs.iter().zip(&hits) {
                if hit {
                    self.read_hits.fetch_add(1, Ordering::Relaxed);
                    self.dedup.mark_known(key.digest);
                } else {
                    self.read_misses.fetch_add(1, Ordering::Relaxed);
                    self.dedup.invalidate(&key.digest);
                }
            }
            return Ok(hits);
        }
        if let Some(seg) = &self.segment {
            let reqs: Vec<(ExternalKvKey, usize, usize)> = specs
                .iter()
                .map(|(k, slot_off, _, _, data_len)| (k.clone(), *slot_off, *data_len))
                .collect();
            let hits = seg.read_batch_into_slab(slab, &reqs, self.config.ttl_secs, self.usrbio.as_ref())?;
            for ((key, _, _, _, _), &hit) in specs.iter().zip(&hits) {
                if hit {
                    self.read_hits.fetch_add(1, Ordering::Relaxed);
                    self.dedup.mark_known(key.digest);
                } else {
                    self.read_misses.fetch_add(1, Ordering::Relaxed);
                    self.dedup.invalidate(&key.digest);
                }
            }
            return Ok(hits);
        }
        // Object mode direct read into slab.
        let now = SystemTime::now();
        let mut hits = vec![false; specs.len()];
        if let Some(driver) = &self.usrbio {
            let mut open_regs = Vec::new();
            let mut ops = Vec::new();
            let mut op_indices = Vec::new();
            for (idx, (key, slot_off, _, _, data_len)) in specs.iter().enumerate() {
                let path = self.entry_path(key);
                let Ok(file) = File::open(&path) else {
                    self.read_misses.fetch_add(1, Ordering::Relaxed);
                    self.dedup.invalidate(&key.digest);
                    continue;
                };
                let Ok(meta) = file.metadata() else {
                    self.read_misses.fetch_add(1, Ordering::Relaxed);
                    continue;
                };
                let total_len = HEADER_LEN + *data_len;
                if meta.len() != total_len as u64 {
                    self.read_misses.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                if let Ok(modified) = meta.modified() {
                    if self.is_expired(modified, now) {
                        self.read_misses.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    self.maybe_touch(&path, modified, now);
                }
                let reg = driver.register_file(file)?;
                ops.push((reg.raw_fd(), 0u64, *slot_off, total_len));
                open_regs.push(reg);
                op_indices.push(idx);
            }
            if !ops.is_empty() {
                let direct_done = driver.try_direct_slab_io(slab, true, &ops)?;
                if !direct_done {
                    let cap = slab.capacity();
                    let dst = slab.as_mut_slice(cap);
                    for &(fd, file_off, slab_off, len) in &ops {
                        driver.read_exact_registered(fd, file_off, &mut dst[slab_off..slab_off + len])?;
                    }
                }
                drop(open_regs);
                let buf = slab.as_slice(slab.capacity());
                for &idx in &op_indices {
                    let (ref key, slot_off, _, _, data_len) = specs[idx];
                    let hdr = &buf[slot_off..slot_off + HEADER_LEN];
                    if &hdr[0..8] == MAGIC
                        && u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize == data_len
                    {
                        hits[idx] = true;
                        self.read_hits.fetch_add(1, Ordering::Relaxed);
                        self.dedup.mark_known(key.digest);
                    } else {
                        self.read_misses.fetch_add(1, Ordering::Relaxed);
                        self.dedup.invalidate(&key.digest);
                    }
                }
            }
            return Ok(hits);
        }
        let cap = slab.capacity();
        let dst = slab.as_mut_slice(cap);
        for (idx, (key, slot_off, _, _, data_len)) in specs.iter().enumerate() {
            let path = self.entry_path(key);
            let Ok(file) = File::open(&path) else {
                self.read_misses.fetch_add(1, Ordering::Relaxed);
                self.dedup.invalidate(&key.digest);
                continue;
            };
            let Ok(meta) = file.metadata() else {
                self.read_misses.fetch_add(1, Ordering::Relaxed);
                continue;
            };
            let total_len = HEADER_LEN + *data_len;
            if meta.len() != total_len as u64 {
                self.read_misses.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            if let Ok(modified) = meta.modified() {
                if self.is_expired(modified, now) {
                    self.read_misses.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                self.maybe_touch(&path, modified, now);
            }
            let slice = &mut dst[*slot_off..*slot_off + total_len];
            if file.read_exact_at(slice, 0).is_ok()
                && &slice[0..8] == MAGIC
                && u64::from_le_bytes(slice[8..16].try_into().unwrap()) as usize == *data_len
            {
                hits[idx] = true;
                self.read_hits.fetch_add(1, Ordering::Relaxed);
                self.dedup.mark_known(key.digest);
            } else {
                self.read_misses.fetch_add(1, Ordering::Relaxed);
                self.dedup.invalidate(&key.digest);
            }
        }
        Ok(hits)
    }
    fn is_expired(&self, modified: SystemTime, now: SystemTime) -> bool {
        let Some(ttl_secs) = self.config.ttl_secs else {
            return false;
        };
        now.duration_since(modified)
            .is_ok_and(|age| age >= Duration::from_secs(ttl_secs))
    }

    fn maybe_touch(&self, path: &Path, modified: SystemTime, now: SystemTime) {
        let interval = self.config.touch_interval_secs;
        if interval == 0 {
            return;
        }
        let should_touch = now
            .duration_since(modified)
            .is_ok_and(|age| age >= Duration::from_secs(interval));
        if !should_touch {
            return;
        }
        if let Ok(file) = OpenOptions::new().write(true).open(path) {
            let _ = file.set_modified(now);
        }
    }

    /// Lightweight existence/freshness check without reading payload bytes.
    fn exists_sync(&self, key: &ExternalKvKey, expected_bytes: usize) -> Result<bool> {
        if let Some(driver) = &self.kvcache {
            let present = driver.check_batch(&[key.to_kvcache_blob_key()])?[0];
            if present {
                self.dedup.mark_known(key.digest);
            }
            return Ok(present);
        }
        if let Some(seg) = &self.segment {
            let present = seg.exists(&key.digest, expected_bytes, self.config.ttl_secs);
            if present {
                self.dedup.mark_known(key.digest);
            }
            return Ok(present);
        }
        let path = self.entry_path(key);
        let meta = match fs::metadata(&path) {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(err) => return Err(err.into())};
        if !meta.is_file() || meta.len() != (HEADER_LEN + expected_bytes) as u64 {
            return Ok(false);
        }
        if let Ok(modified) = meta.modified() {
            if self.is_expired(modified, SystemTime::now()) {
                return Ok(false);
            }
        }
        self.dedup.mark_known(key.digest);
        Ok(true)
    }

    fn exists_batch_sync(&self, keys: &[(ExternalKvKey, usize)]) -> Result<Vec<bool>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(driver) = &self.kvcache {
            let blob_keys: Vec<KvCacheBlobKey> = keys
                .iter()
                .map(|(key, _)| key.to_kvcache_blob_key())
                .collect();
            let results = driver.check_batch(&blob_keys)?;
            for ((key, _), &present) in keys.iter().zip(&results) {
                if present {
                    self.dedup.mark_known(key.digest);
                }
            }
            return Ok(results);
        }
        if let Some(seg) = &self.segment {
            let results = seg.exists_batch(keys, self.config.ttl_secs);
            for ((key, _), &present) in keys.iter().zip(&results) {
                if present {
                    self.dedup.mark_known(key.digest);
                }
            }
            return Ok(results);
        }
        keys.iter()
            .map(|(key, bytes)| self.exists_sync(key, *bytes))
            .collect()
    }

    /// Read full payload for `key`. Returns `Ok(None)` on miss, expiry, or size mismatch.
    fn get_sync(&self, key: &ExternalKvKey, expected_bytes: usize) -> Result<Option<Vec<u8>>> {
        if let Some(driver) = &self.kvcache {
            self.reads.fetch_add(1, Ordering::Relaxed);
            let Some(pool) = &self.slab_pool else {
                return Err(DataFlowError::Invalid("three_fs_kvcache requires slab pool".into()));
            };
            let req_len = driver.required_buf_len(expected_bytes);
            if req_len > pool.slab_bytes() {
                self.read_errors.fetch_add(1, Ordering::Relaxed);
                return Err(DataFlowError::Invalid(format!(
                    "three_fs_kvcache blob ({expected_bytes}B, ec_buf={req_len}B) exceeds passthrough_slab_bytes ({})",
                    pool.slab_bytes()
                )));
            }
            let Some(slab_lease) = pool.checkout_blocking() else {
                return Err(DataFlowError::Transfer("external_kv slab pool unavailable".into()));
            };
            match driver.read_into_slab(
                slab_lease.slab(),
                &[(key.to_kvcache_blob_key(), 0, req_len, expected_bytes)],
            ) {
                Ok(hits) if hits.first().copied().unwrap_or(false) => {
                    self.read_hits.fetch_add(1, Ordering::Relaxed);
                    self.dedup.mark_known(key.digest);
                    return Ok(Some(slab_lease.slab().as_slice(expected_bytes).to_vec()));
                }
                Ok(_) => {
                    self.read_misses.fetch_add(1, Ordering::Relaxed);
                    self.dedup.invalidate(&key.digest);
                    return Ok(None);
                }
                Err(err) => {
                    if matches!(err, DataFlowError::Quarantined(_)) {
                        slab_lease.quarantine();
                    }
                    self.read_errors.fetch_add(1, Ordering::Relaxed);
                    return Err(err);
                }
            }
        }
        if let Some(seg) = &self.segment {
            self.reads.fetch_add(1, Ordering::Relaxed);
            match seg.read_into_vec(&key.digest, expected_bytes, self.config.ttl_secs, self.usrbio.as_ref()) {
                Ok(Some(payload)) => {
                    self.read_hits.fetch_add(1, Ordering::Relaxed);
                    self.dedup.mark_known(key.digest);
                    return Ok(Some(payload));
                }
                Ok(None) => {
                    self.read_misses.fetch_add(1, Ordering::Relaxed);
                    self.dedup.invalidate(&key.digest);
                    return Ok(None);
                }
                Err(err) => {
                    self.read_errors.fetch_add(1, Ordering::Relaxed);
                    return Err(err);
                }
            }
        }
        self.reads.fetch_add(1, Ordering::Relaxed);
        let path = self.entry_path(key);
        let mut file = match File::open(&path) {
            Ok(file) => file,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                self.read_misses.fetch_add(1, Ordering::Relaxed);
                self.dedup.invalidate(&key.digest);
                return Ok(None);
            }
            Err(err) => {
                self.read_errors.fetch_add(1, Ordering::Relaxed);
                return Err(err.into());
            }
        };
        let meta = match file.metadata() {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                self.read_misses.fetch_add(1, Ordering::Relaxed);
                return Ok(None);
            }
            Err(err) => {
                self.read_errors.fetch_add(1, Ordering::Relaxed);
                return Err(err.into());
            }
        };
        if meta.len() != (HEADER_LEN + expected_bytes) as u64 {
            self.read_misses.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        let now = SystemTime::now();
        if let Ok(modified) = meta.modified() {
            if self.is_expired(modified, now) {
                self.read_misses.fetch_add(1, Ordering::Relaxed);
                return Ok(None);
            }
            self.maybe_touch(&path, modified, now);
        }
        if let Some(driver) = &self.usrbio {
            let mut combined = vec![0u8; HEADER_LEN + expected_bytes];
            if let Err(err) = driver.read_exact(file.as_raw_fd(), 0, &mut combined) {
                self.read_errors.fetch_add(1, Ordering::Relaxed);
                return Err(err);
            }
            if &combined[0..8] != MAGIC {
                self.read_misses.fetch_add(1, Ordering::Relaxed);
                return Ok(None);
            }
            let stored_len = u64::from_le_bytes(combined[8..16].try_into().unwrap()) as usize;
            if stored_len != expected_bytes {
                self.read_misses.fetch_add(1, Ordering::Relaxed);
                return Ok(None);
            }
            combined.copy_within(HEADER_LEN.., 0);
            combined.truncate(expected_bytes);
            self.read_hits.fetch_add(1, Ordering::Relaxed);
            self.dedup.mark_known(key.digest);
            return Ok(Some(combined));
        }
        let mut header = [0u8; HEADER_LEN];
        let mut payload = vec![0u8; expected_bytes];
        {
            if let Err(err) = file.read_exact(&mut header) {
                self.read_misses.fetch_add(1, Ordering::Relaxed);
                if err.kind() == std::io::ErrorKind::UnexpectedEof {
                    return Ok(None);
                }
                self.read_errors.fetch_add(1, Ordering::Relaxed);
                return Err(err.into());
            }
            if let Err(err) = file.read_exact(&mut payload) {
                self.read_misses.fetch_add(1, Ordering::Relaxed);
                if err.kind() == std::io::ErrorKind::UnexpectedEof {
                    return Ok(None);
                }
                self.read_errors.fetch_add(1, Ordering::Relaxed);
                return Err(err.into());
            }
        }
        if &header[0..8] != MAGIC {
            self.read_misses.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        let stored_len = u64::from_le_bytes(header[8..16].try_into().unwrap()) as usize;
        if stored_len != expected_bytes {
            self.read_misses.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        self.read_hits.fetch_add(1, Ordering::Relaxed);
        self.dedup.mark_known(key.digest);
        Ok(Some(payload))
    }

    fn get_batch_sync(&self, keys: &[(ExternalKvKey, usize)]) -> Result<Vec<Option<Vec<u8>>>> {
        if let Some(driver) = &self.kvcache {
            let Some(pool) = &self.slab_pool else {
                return Err(DataFlowError::Invalid("three_fs_kvcache requires slab pool".into()));
            };
            let slab_cap = pool.slab_bytes();
            let mut results: Vec<Option<Vec<u8>>> = vec![None; keys.len()];
            let mut cursor = 0usize;
            while cursor < keys.len() {
                let mut wave_end = cursor;
                let mut used = 0usize;
                let mut entries = Vec::new();
                while wave_end < keys.len() {
                    let req_len = driver.required_buf_len(keys[wave_end].1);
                    if req_len > slab_cap {
                        if !entries.is_empty() {
                            break;
                        }
                        return Err(DataFlowError::Invalid("three_fs_kvcache blob exceeds slab_bytes".into()));
                    }
                    if used + req_len > slab_cap {
                        break;
                    }
                    entries.push((keys[wave_end].0.to_kvcache_blob_key(), used, req_len, keys[wave_end].1));
                    used += req_len;
                    wave_end += 1;
                }
                self.reads.fetch_add(entries.len() as u64, Ordering::Relaxed);
                let Some(slab_lease) = pool.checkout_blocking() else {
                    return Err(DataFlowError::Transfer("external_kv slab pool unavailable".into()));
                };
                match driver.read_into_slab(slab_lease.slab(), &entries) {
                    Ok(hits) => {
                        let full = slab_lease.slab().as_slice(slab_lease.slab().capacity());
                        for (local_i, &hit) in hits.iter().enumerate() {
                            let orig_i = cursor + local_i;
                            if hit {
                                let (_, off, _, len) = entries[local_i];
                                results[orig_i] = Some(full[off..off + len].to_vec());
                                self.read_hits.fetch_add(1, Ordering::Relaxed);
                                self.dedup.mark_known(keys[orig_i].0.digest);
                            } else {
                                self.read_misses.fetch_add(1, Ordering::Relaxed);
                                self.dedup.invalidate(&keys[orig_i].0.digest);
                            }
                        }
                    }
                    Err(err) => {
                        if matches!(err, DataFlowError::Quarantined(_)) {
                            slab_lease.quarantine();
                        }
                        self.read_errors.fetch_add(entries.len() as u64, Ordering::Relaxed);
                        return Err(err);
                    }
                }
                cursor = wave_end;
            }
            return Ok(results);
        }
        if let Some(seg) = &self.segment {
            self.reads.fetch_add(keys.len() as u64, Ordering::Relaxed);
            let results = seg.read_batch_into_vecs(keys, self.config.ttl_secs, self.usrbio.as_ref())?;
            for ((key, _), res) in keys.iter().zip(&results) {
                if res.is_some() {
                    self.read_hits.fetch_add(1, Ordering::Relaxed);
                    self.dedup.mark_known(key.digest);
                } else {
                    self.read_misses.fetch_add(1, Ordering::Relaxed);
                    self.dedup.invalidate(&key.digest);
                }
            }
            return Ok(results);
        }
        let Some(driver) = &self.usrbio else {
            if keys.len() <= 1 {
                return keys
                    .iter()
                    .map(|(key, expected)| self.get_sync(key, *expected))
                    .collect();
            }
            let workers = keys.len().min(8);
            let chunk_size = keys.len().div_ceil(workers);
            let chunk_results: Vec<Result<Vec<Option<Vec<u8>>>>> = std::thread::scope(|scope| {
                let handles: Vec<_> = keys
                    .chunks(chunk_size)
                    .map(|chunk| {
                        scope.spawn(move || {
                            chunk
                                .iter()
                                .map(|(key, expected)| self.get_sync(key, *expected))
                                .collect::<Result<Vec<_>>>()
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(DataFlowError::Transfer("external_kv batch reader panicked".into()))
                        })
                    })
                    .collect()
            });
            let mut out = Vec::with_capacity(keys.len());
            for chunk in chunk_results {
                out.extend(chunk?);
            }
            return Ok(out);
        };
        let now = SystemTime::now();
        let mut results: Vec<Option<Vec<u8>>> = vec![None; keys.len()];
        let mut open_files: Vec<(usize, File, usize, Vec<u8>)> = Vec::with_capacity(keys.len());

        for (idx, (key, expected_bytes)) in keys.iter().enumerate() {
            self.reads.fetch_add(1, Ordering::Relaxed);
            let path = self.entry_path(key);
            let file = match File::open(&path) {
                Ok(file) => file,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    self.read_misses.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                Err(err) => {
                    self.read_errors.fetch_add(1, Ordering::Relaxed);
                    return Err(err.into());
                }
            };
            let meta = match file.metadata() {
                Ok(meta) => meta,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    self.read_misses.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                Err(err) => {
                    self.read_errors.fetch_add(1, Ordering::Relaxed);
                    return Err(err.into());
                }
            };
            if meta.len() != (HEADER_LEN + *expected_bytes) as u64 {
                self.read_misses.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            if let Ok(modified) = meta.modified() {
                if self.is_expired(modified, now) {
                    self.read_misses.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                self.maybe_touch(&path, modified, now);
            }
            open_files.push((idx, file, *expected_bytes, vec![0u8; HEADER_LEN + *expected_bytes]));
        }

        if !open_files.is_empty() {
            let mut ops: Vec<(libc::c_int, u64, &mut [u8])> = open_files
                .iter_mut()
                .map(|(_, file, _, buf)| (file.as_raw_fd(), 0u64, buf.as_mut_slice()))
                .collect();
            if let Err(err) = driver.batch_read(&mut ops, false) {
                self.read_errors.fetch_add(1, Ordering::Relaxed);
                return Err(err);
            }
            for (idx, _, expected_bytes, mut buf) in open_files {
                if &buf[0..8] != MAGIC {
                    self.read_misses.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                let stored_len = u64::from_le_bytes(buf[8..16].try_into().unwrap()) as usize;
                if stored_len != expected_bytes {
                    self.read_misses.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                buf.copy_within(HEADER_LEN.., 0);
                buf.truncate(expected_bytes);
                self.read_hits.fetch_add(1, Ordering::Relaxed);
                self.dedup.mark_known(keys[idx].0.digest);
                results[idx] = Some(buf);
            }
        }
        Ok(results)
    }

    /// Idempotent atomic write (`tmp -> rename`). Duplicate concurrent writes
    /// are safe because the payload is immutable for a given `ExternalKvKey`.
    fn put_sync(&self, key: &ExternalKvKey, payload: &[u8]) -> Result<bool> {
        if let Some(driver) = &self.kvcache {
            let Some(pool) = &self.slab_pool else {
                return Err(DataFlowError::Invalid("three_fs_kvcache requires slab pool".into()));
            };
            let req_len = driver.required_buf_len(payload.len());
            if req_len > pool.slab_bytes() {
                self.write_errors.fetch_add(1, Ordering::Relaxed);
                return Err(DataFlowError::Invalid("three_fs_kvcache blob exceeds slab_bytes".into()));
            }
            let Some(mut slab_lease) = pool.checkout_blocking() else {
                return Err(DataFlowError::Transfer("external_kv slab pool unavailable".into()));
            };
            slab_lease.slab_mut().as_mut_slice(payload.len()).copy_from_slice(payload);
            match driver.write_from_slab(
                slab_lease.slab(),
                &[(key.to_kvcache_blob_key(), 0, req_len, payload.len())],
            ) {
                Ok(outcomes) => match outcomes.first().copied().unwrap_or(KvCacheWriteOutcome::Failed) {
                    KvCacheWriteOutcome::Written => {
                        self.writes.fetch_add(1, Ordering::Relaxed);
                        self.dedup.mark_known(key.digest);
                        return Ok(true);
                    }
                    KvCacheWriteOutcome::AlreadyExists => {
                        self.dedup_remote_skips.fetch_add(1, Ordering::Relaxed);
                        self.write_skipped.fetch_add(1, Ordering::Relaxed);
                        self.dedup.mark_known(key.digest);
                        return Ok(false);
                    }
                    KvCacheWriteOutcome::Failed => {
                        self.write_errors.fetch_add(1, Ordering::Relaxed);
                        return Err(DataFlowError::Transfer("3FS KVCache write failed".into()));
                    }
                },
                Err(err) => {
                    if matches!(err, DataFlowError::Quarantined(_)) {
                        slab_lease.quarantine();
                    }
                    self.write_errors.fetch_add(1, Ordering::Relaxed);
                    return Err(err);
                }
            }
        }
        if let Some(seg) = &self.segment {
            match seg.put_bytes(key.digest, payload, self.config.ttl_secs, self.usrbio.as_ref()) {
                Ok(true) => {
                    self.writes.fetch_add(1, Ordering::Relaxed);
                    self.dedup.mark_known(key.digest);
                    return Ok(true);
                }
                Ok(false) => {
                    self.write_skipped.fetch_add(1, Ordering::Relaxed);
                    self.dedup.mark_known(key.digest);
                    return Ok(false);
                }
                Err(err) => {
                    self.write_errors.fetch_add(1, Ordering::Relaxed);
                    return Err(err);
                }
            }
        }
        let (bucket, name) = key.bucket_and_name();
        let bucket_dir = self.base_dir.join(bucket);
        let final_path = bucket_dir.join(format!("{name}.kv"));
        if let Ok(meta) = fs::metadata(&final_path) {
            if meta.is_file() && meta.len() == (HEADER_LEN + payload.len()) as u64 {
                let fresh = meta
                    .modified()
                    .map_or(true, |modified| !self.is_expired(modified, SystemTime::now()));
                if fresh {
                    self.write_skipped.fetch_add(1, Ordering::Relaxed);
                    self.dedup.mark_known(key.digest);
                    return Ok(false);
                }
            }
        }
        fs::create_dir_all(&bucket_dir)?;
        let seq = self.nonce.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let tmp_path = bucket_dir.join(format!("{name}.{}.{pid}.{seq}.{nanos}.tmp", self.instance_id));

        let write_result = (|| -> Result<()> {
            let mut file = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            let mut header = [0u8; HEADER_LEN];
            header[0..8].copy_from_slice(MAGIC);
            header[8..16].copy_from_slice(&(payload.len() as u64).to_le_bytes());
            if let Some(driver) = &self.usrbio {
                let mut combined = Vec::with_capacity(HEADER_LEN + payload.len());
                combined.extend_from_slice(&header);
                combined.extend_from_slice(payload);
                file.set_len(combined.len() as u64)?;
                driver.write_all(file.as_raw_fd(), 0, &combined)?;
            } else {
                file.write_all(&header)?;
                file.write_all(payload)?;
            }
            if self.config.sync_data {
                file.sync_data()?;
            }
            drop(file);
            fs::rename(&tmp_path, &final_path)?;
            Ok(())
        })();

        match write_result {
            Ok(()) => {
                self.writes.fetch_add(1, Ordering::Relaxed);
                self.dedup.mark_known(key.digest);
                Ok(true)
            }
            Err(err) => {
                let _ = fs::remove_file(&tmp_path);
                self.write_errors.fetch_add(1, Ordering::Relaxed);
                Err(err)
            }
        }
    }

    /// Run one GC pass enforcing:
    /// 1. Orphan `.tmp` cleanup (older than `tmp_grace_secs`)
    /// 2. TTL expiration (if `ttl_secs` is configured)
    /// 3. Capacity high/low watermark eviction (oldest mtime first) if `max_capacity_bytes` is configured.
    fn run_gc_pass(&self) -> Result<ExternalKvGcReport> {
        if self.kvcache.is_some() {
            // 3FS vnext KVCache manages TTL & LRU capacity eviction server-side.
            return Ok(ExternalKvGcReport::default());
        }
        if let Some(seg) = &self.segment {
            let (report, evicted) = seg.run_gc(
                self.config.ttl_secs,
                self.config.max_capacity_bytes,
                self.config.high_percent,
                self.config.low_percent,
                self.usrbio.as_ref(),
            )?;
            self.dedup.invalidate_many(&evicted);
            return Ok(report);
        }
        let now = SystemTime::now();
        let mut report = ExternalKvGcReport::default();
        let mut live_entries: Vec<(SystemTime, u64, PathBuf)> = Vec::new();

        let top_entries = match fs::read_dir(&self.base_dir) {
            Ok(iter) => iter,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(report),
            Err(err) => return Err(err.into())};

        for bucket_entry in top_entries {
            let Ok(bucket_entry) = bucket_entry else {
                report.errors += 1;
                continue;
            };
            let bucket_path = bucket_entry.path();
            if !bucket_path.is_dir() {
                continue;
            }
            let Ok(files) = fs::read_dir(&bucket_path) else {
                report.errors += 1;
                continue;
            };
            for file_entry in files {
                let Ok(file_entry) = file_entry else {
                    report.errors += 1;
                    continue;
                };
                let path = file_entry.path();
                let Ok(meta) = file_entry.metadata() else {
                    continue;
                };
                if !meta.is_file() {
                    continue;
                }
                report.scanned_files += 1;
                let size = meta.len();
                let modified = meta.modified().unwrap_or(UNIX_EPOCH);
                let name = file_entry.file_name();
                let name_str = name.to_string_lossy();

                if name_str.ends_with(".tmp") {
                    let stale = now
                        .duration_since(modified)
                        .is_ok_and(|age| age >= Duration::from_secs(self.config.tmp_grace_secs));
                    if stale {
                        if fs::remove_file(&path).is_ok() {
                            report.tmp_removed += 1;
                        } else {
                            report.errors += 1;
                        }
                    }
                    continue;
                }

                if !name_str.ends_with(".kv") {
                    continue;
                }

                report.total_bytes_before = report.total_bytes_before.saturating_add(size);
                if self.is_expired(modified, now) {
                    if fs::remove_file(&path).is_ok() {
                        report.expired_removed += 1;
                        if let Some(digest) = name_str.strip_suffix(".kv").and_then(Self::parse_hex_digest) {
                            self.dedup.invalidate(&digest);
                        }
                    } else {
                        report.errors += 1;
                        live_entries.push((modified, size, path));
                    }
                    continue;
                }
                live_entries.push((modified, size, path));
            }
        }

        let mut remaining_bytes: u64 = live_entries.iter().map(|(_, size, _)| *size).sum();

        if let Some(max_bytes) = self.config.max_capacity_bytes {
            let high_bytes = max_bytes.saturating_mul(self.config.high_percent as u64) / 100;
            let low_bytes = max_bytes.saturating_mul(self.config.low_percent as u64) / 100;
            if remaining_bytes > high_bytes {
                live_entries.sort_by_key(|(modified, _, _)| *modified);
                for (_, size, path) in live_entries {
                    if remaining_bytes <= low_bytes {
                        break;
                    }
                    match fs::remove_file(&path) {
                        Ok(()) => {
                            remaining_bytes = remaining_bytes.saturating_sub(size);
                            report.capacity_removed += 1;
                            if let Some(digest) = path
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .and_then(Self::parse_hex_digest)
                            {
                                self.dedup.invalidate(&digest);
                            }
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                            remaining_bytes = remaining_bytes.saturating_sub(size);
                        }
                        Err(_) => {
                            report.errors += 1;
                        }
                    }
                }
            }
        }

        report.total_bytes_after = remaining_bytes;
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_page(id: u64) -> PageIdentity {
        PageIdentity {
            parameter: "model:kv_cache".into(),
            revision: "rev1".into(),
            schema: "native-paged-v2".into(),
            component: "layer0_k".into(),
            page_id: id}
    }

    fn test_config(root: &Path, sub: Option<&str>) -> ExternalKvConfig {
        let mut cfg = ExternalKvConfig::default_for_root(root.to_path_buf());
        cfg.sub_path = sub.map(str::to_owned);
        cfg.usrbio_entries = 16;
        cfg.usrbio_buffer_bytes = 1024 * 1024;
        cfg.usrbio_timeout_ms = 5000;
        cfg.write_workers = 2;
        cfg.write_queue_capacity = 64;
        cfg.gc_interval_ms = 0;
        cfg.tmp_grace_secs = 60;
        cfg.touch_interval_secs = 0;
        cfg
    }

    #[test]
    fn put_get_idempotent_and_sub_path_isolated() {
        let dir = tempfile::tempdir().unwrap();
        let store_a = ExternalKvStore::open("ns".into(), test_config(dir.path(), Some("model_a"))).unwrap();
        let store_b = ExternalKvStore::open("ns".into(), test_config(dir.path(), Some("model_b"))).unwrap();
        let page = test_page(42);
        let key = store_a.key_for(&page, "canonical", 16);
        assert_eq!(store_a.get_sync(&key, 16).unwrap(), None);
        assert!(store_a.put_sync(&key, &[7u8; 16]).unwrap());
        assert!(!store_a.put_sync(&key, &[7u8; 16]).unwrap());
        assert_eq!(store_a.get_sync(&key, 16).unwrap(), Some(vec![7u8; 16]));
        assert_eq!(store_b.get_sync(&key, 16).unwrap(), None);
        assert_eq!(store_a.get_sync(&key, 32).unwrap(), None);
    }

    #[test]
    fn sub_path_rejects_traversal_and_absolute() {
        let dir = tempfile::tempdir().unwrap();
        for bad in ["", "/abs", "../escape", "a/../b", "./dot"] {
            let mut cfg = test_config(dir.path(), Some(bad));
            assert!(cfg.validate().is_err(), "expected invalid sub_path: {bad}");
            cfg.sub_path = None;
            assert!(cfg.validate().is_ok());
        }
    }

    #[test]
    fn gc_enforces_ttl_and_capacity_watermarks() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = test_config(dir.path(), Some("qwen3"));
        cfg.ttl_secs = Some(60);
        cfg.max_capacity_bytes = Some(300);
        cfg.high_percent = 80;
        cfg.low_percent = 50;
        let store = ExternalKvStore::open("ns".into(), cfg).unwrap();

        let now = SystemTime::now();
        for id in 0..5u64 {
            let key = store.key_for(&test_page(id), "canonical", 64);
            store.put_sync(&key, &[id as u8; 64]).unwrap();
            let path = store.entry_path(&key);
            let age = if id == 0 {
                Duration::from_secs(120)
            } else {
                Duration::from_secs(50 - id * 5)
            };
            let file = OpenOptions::new().write(true).open(&path).unwrap();
            file.set_modified(now - age).unwrap();
        }

        assert_eq!(
            store.get_sync(&store.key_for(&test_page(0), "canonical", 64), 64).unwrap(),
            None
        );

        let report = store.run_gc_pass().unwrap();
        assert_eq!(report.expired_removed, 1);
        assert!(report.capacity_removed >= 2);
        assert!(report.total_bytes_after <= 160);
        assert_eq!(
            store.get_sync(&store.key_for(&test_page(4), "canonical", 64), 64).unwrap(),
            Some(vec![4u8; 64])
        );
    }

    #[test]
    fn replica_eviction_spills_and_external_kv_restores_into_local_pool() {
        omni_native_runtime::task::block_on(async {
            use crate::global_param::{
                local_transport::LocalTransport,
                replicas::{Location, ReplicaKey, ReplicaStore, StorageMedium},
            };

            let dir = tempfile::tempdir().unwrap();
            let external = ExternalKvStore::open(
                "cluster-ns".into(),
                test_config(dir.path(), Some("deepseek_v2")),
            )
            .unwrap();

            let transport = Arc::new(LocalTransport::default());
            let host = ReplicaKey {
                layout: "canonical".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "cpu-tier".into(),
                    storage: StorageMedium::Host {
                        numa: None,
                        pinned: false}}};
            transport
                .register_location(host.location.clone(), 4, 32)
                .unwrap();
            let store = Arc::new(ReplicaStore::new(transport));store.bind_external_kv(external.clone()).unwrap();

            let page = test_page(99);
            let payload = vec![0x5Au8; 32];
            let lease = store.initialize(&page, &host, &payload).await.unwrap();
            drop(lease);

            // Eviction spills the Host page to external KV in the background.
            store.evict(&page, &host).await.unwrap();
            assert!(store.acquire(&page, &host).is_err());

            let kv_key = external.key_for(&page, &host.layout, 32);
            let deadline = std::time::Instant::now() + Duration::from_secs(3);
            while !external.exists_sync(&kv_key, 32).unwrap() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "background external_kv spill did not complete"
                );
                std::thread::sleep(Duration::from_millis(10));
            }

            // Materialize back from external KV into the local pool without Redis.
            assert!(
                store
                    .materialize_from_external_kv(&[(page.clone(), host.clone(), 32)])
                    .await
                    .unwrap()
            );
            let restored = store.acquire(&page, &host).unwrap();
            assert_eq!(restored.read().unwrap(), payload);
        });
    }

    #[test]
    fn publish_enqueues_nonblocking_async_backup_without_eviction() {
        omni_native_runtime::task::block_on(async {
            use crate::global_param::{
                local_transport::LocalTransport,
                replicas::{Location, ReplicaKey, ReplicaStore, StorageMedium},
            };

            let dir = tempfile::tempdir().unwrap();
            let external = ExternalKvStore::open(
                "recovery-ns".into(),
                test_config(dir.path(), Some("qwen3_omni")),
            )
            .unwrap();

            let transport = Arc::new(LocalTransport::default());
            let host = ReplicaKey {
                layout: "canonical".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "hot-pool".into(),
                    storage: StorageMedium::Host {
                        numa: None,
                        pinned: false}}};
            transport.register_location(host.location.clone(), 4, 32).unwrap();
            let store = Arc::new(ReplicaStore::new(transport.clone()));store.bind_external_kv(external.clone()).unwrap();

            let page = test_page(777);
            let payload = vec![0xABu8; 32];
            let allocation = transport.allocate_replica(&host.location, 32).unwrap();
            assert!(matches!(
                transport.write_replica(&allocation, &payload),
                crate::memory::Completion::Complete
            ));
            let leases = store
                .adopt_completed(&[(page.clone(), host.clone(), allocation)], || {})
                .await
                .unwrap();
            drop(leases);

            // Without evicting from local memory, the dedicated background writer
            // asynchronously persists the newly published page to external KV.
            let kv_key = external.key_for(&page, &host.layout, 32);
            let deadline = std::time::Instant::now() + Duration::from_secs(3);
            while !external.exists_sync(&kv_key, 32).unwrap() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "on_publish background backup did not complete"
                );
                std::thread::sleep(Duration::from_millis(10));
            }
            assert_eq!(external.get_sync(&kv_key, 32).unwrap(), Some(payload));
            assert!(external.stats().write_enqueued >= 1);
            assert!(!external.stats().usrbio_active);
        });
    }

    #[test]
    fn multi_component_page_bundles_into_one_file_and_restores_all_components() {
        omni_native_runtime::task::block_on(async {
            use crate::global_param::{
                local_transport::LocalTransport,
                replicas::{Location, ReplicaKey, ReplicaStore, StorageMedium},
            };

            let dir = tempfile::tempdir().unwrap();
            let external = ExternalKvStore::open(
                "bundle-ns".into(),
                test_config(dir.path(), Some("deepseek_bundled")),
            )
            .unwrap();

            let transport = Arc::new(LocalTransport::default());
            let host = ReplicaKey {
                layout: "canonical".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "bundle-pool".into(),
                    storage: StorageMedium::Host {
                        numa: None,
                        pinned: false}}};
            transport.register_location(host.location.clone(), 8, 32).unwrap();
            let store = Arc::new(ReplicaStore::new(transport.clone()));store.bind_external_kv(external.clone()).unwrap();

            let components = ["layer0_k", "layer0_v", "layer1_k", "layer1_v"];
            let mut rows = Vec::new();
            for (idx, comp) in components.iter().enumerate() {
                let page = PageIdentity {
                    parameter: "model:kv_cache".into(),
                    revision: "rev1".into(),
                    schema: "native-paged-v2".into(),
                    component: (*comp).into(),
                    page_id: 55};
                let alloc = transport.allocate_replica(&host.location, 32).unwrap();
                let payload = vec![(0x10 + idx) as u8; 32];
                assert!(matches!(
                    transport.write_replica(&alloc, &payload),
                    crate::memory::Completion::Complete
                ));
                rows.push((page, host.clone(), alloc));
            }

            let leases = store.adopt_completed(&rows, || {}).await.unwrap();
            drop(leases);

            let specs: Vec<(&str, &str, usize)> = components.iter().map(|&c| (c, "canonical", 32)).collect();
            let bundle_key = external.bundle_key_for("model:kv_cache", "rev1", "native-paged-v2", 55, &specs);
            let deadline = std::time::Instant::now() + Duration::from_secs(3);
            while !external.exists_sync(&bundle_key, 32 * components.len()).unwrap() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "bundled external_kv write did not complete"
                );
                std::thread::sleep(Duration::from_millis(10));
            }
            // Exactly 1 bundled file was written for all 4 components.
            assert_eq!(external.stats().writes, 1);

            // Evict all 4 components locally and restore them from the single bundled file.
            for (page, key, _) in &rows {
                store.evict(page, key).await.unwrap();
            }
            let restore_req: Vec<(PageIdentity, ReplicaKey, usize)> = rows
                .iter()
                .map(|(p, k, _)| (p.clone(), k.clone(), 32))
                .collect();
            assert!(store.materialize_from_external_kv(&restore_req).await.unwrap());
            for (idx, (page, key, _)) in rows.iter().enumerate() {
                let lease = store.acquire(page, key).unwrap();
                assert_eq!(lease.read().unwrap(), vec![(0x10 + idx) as u8; 32]);
            }
        });
    }

    #[test]
    fn write_queue_close_drops_unstarted_tasks_and_caps_queued_leases() {
        omni_native_runtime::task::block_on(async {
            use crate::{
                global_param::{
                    local_transport::LocalTransport,
                    replicas::{Location, ReplicaKey, ReplicaStore, StorageMedium}},
                Transport};

            let transport = Arc::new(LocalTransport::default());
            let host = ReplicaKey {
                layout: "canonical".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "hot".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false }},
            };
            transport.register_location(host.location.clone(), 8, 16).unwrap();
            let store = Arc::new(ReplicaStore::new(transport));

            let queue = WriteQueue::new(16, 2);
            let mut pages = Vec::new();
            for id in 0..4u64 {
                let page = test_page(500 + id);
                let lease = store.initialize(&page, &host, &[id as u8; 16]).await.unwrap();
                let key = ExternalKvKey::from_page("ns", &page, "canonical", 16);
                let pushed = queue.try_push(WriteTask::Lease { key, lease });
                assert_eq!(pushed, id < 2, "queued lease tasks must be bounded to 2");
                pages.push(page);
            }
            // Non-lease payload tasks still fit up to total queue capacity.
            let payload_key = ExternalKvKey::from_page("ns", &test_page(900), "canonical", 16);
            assert!(queue.try_push(WriteTask::Payload { key: payload_key, payload: vec![1u8; 16] }));
            // Pages 0 and 1 are pinned by queued leases until close() discards them.
            assert!(store.evict(&pages[0], &host).await.is_err());
            let dedup = KnownPersistedIndex::new(64);
            assert_eq!(queue.close(&dedup), 3);
            assert!(queue.pop().is_none());
            // Discarded leases must be released immediately so local pages can evict.
            store.evict(&pages[0], &host).await.unwrap();
            store.evict(&pages[1], &host).await.unwrap();
        });
    }

    #[test]
    fn segment_mode_roundtrip_cross_instance_recovery_and_gc() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = test_config(dir.path(), Some("seg_model"));
        cfg.driver = ExternalKvDriver::Posix;
        cfg.storage_mode = ExternalKvStorageMode::Segment;
        cfg.write_workers = 1;
        cfg.segment_bytes = 64 * 1024;
        cfg.max_capacity_bytes = Some(130 * 1024);
        cfg.high_percent = 80;
        cfg.low_percent = 50;

        let store_a = ExternalKvStore::open("ns".into(), cfg.clone()).unwrap();
        // Write 8 x 24 KiB records across multiple 64 KiB segments (forces rollover).
        let mut keys = Vec::new();
        for id in 0..8u64 {
            let key = store_a.key_for(&test_page(id), "canonical", 24 * 1024);
            let payload = vec![(id as u8).wrapping_mul(17).wrapping_add(3); 24 * 1024];
            assert!(store_a.put_sync(&key, &payload).unwrap());
            assert!(!store_a.put_sync(&key, &payload).unwrap());
            keys.push((key, payload));
        }
        // Second independent instance recovers all segments from `.idx` manifests.
        let store_b = ExternalKvStore::open("ns".into(), cfg).unwrap();
        for (key, expected) in &keys {
            assert_eq!(store_b.get_sync(key, expected.len()).unwrap().as_deref(), Some(expected.as_slice()));
        }
        let batch_queries: Vec<(ExternalKvKey, usize)> = keys.iter().map(|(k, p)| (k.clone(), p.len())).collect();
        let batch_out = omni_native_runtime::task::block_on(store_b.get_batch_async(batch_queries)).unwrap();
        assert!(batch_out.iter().all(Option::is_some));

        // GC evicts oldest sealed segments down to watermark while keeping newest live.
        let report = store_a.run_gc_pass().unwrap();
        assert!(report.capacity_removed >= 1, "expected sealed segments evicted: {report:?}");
        assert_eq!(
            store_a.get_sync(&keys[7].0, keys[7].1.len()).unwrap().as_deref(),
            Some(keys[7].1.as_slice())
        );
    }

    #[test]
    fn on_request_finish_flushes_complete_pages_excludes_partial_tails_and_discards_on_cancel() {
        omni_native_runtime::task::block_on(async {
            use crate::{
                global_param::{
                    local_transport::LocalTransport,
                    replicas::{Location, ReplicaKey, ReplicaStore, StorageMedium},
                },
                lifecycle::OwnerToken,
            };

            // Verify serde alias `on_decode_finish` deserializes to `OnRequestFinish`.
            let parsed: ExternalKvWritePolicy = serde_json::from_str("\"on_decode_finish\"").unwrap();
            assert_eq!(parsed, ExternalKvWritePolicy::OnRequestFinish);

            let dir = tempfile::tempdir().unwrap();
            let mut cfg = test_config(dir.path(), Some("decode_finish"));
            cfg.driver = ExternalKvDriver::Posix;
            cfg.storage_mode = ExternalKvStorageMode::Segment;
            cfg.write_policy = ExternalKvWritePolicy::OnRequestFinish;
            cfg.direct_device_passthrough = true;
            cfg.passthrough_slab_bytes = 256 * 1024;
            cfg.passthrough_slab_count = 2;
            let external = ExternalKvStore::open("ns".into(), cfg).unwrap();

            let transport = Arc::new(LocalTransport::default());
            let loc = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "gpu-sim".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            let key = ReplicaKey { layout: "canonical".into(), location: loc.clone() };
            transport.register_location(loc, 8, 4096).unwrap();
            let store = Arc::new(ReplicaStore::new(transport.clone()));
            store.bind_external_kv(external.clone()).unwrap();

            let mut rows_req1 = Vec::new();
            for pid in 10..13u64 {
                let page = test_page(pid);
                let payload = vec![pid as u8; 4096];
                let lease = store.initialize(&page, &key, &payload).await.unwrap();
                rows_req1.push((page, key.clone(), lease.allocation().clone()));
                drop(lease);
            }
            let page_cancel = test_page(20);
            let lease_c = store.initialize(&page_cancel, &key, &[0xCCu8; 4096]).await.unwrap();
            let rows_req2 = vec![(page_cancel.clone(), key.clone(), lease_c.allocation().clone())];
            drop(lease_c);

            let owner = OwnerToken { epoch: 1, id: 7 };
            let mut partial = std::collections::HashSet::new();
            partial.insert(12u64); // page 12 is trailing partial tail
            store.record_request_external_kv_candidates(owner, 1, &rows_req1, &partial);
            store.record_request_external_kv_candidates(owner, 2, &rows_req2, &std::collections::HashSet::new());

            // Nothing persisted before request completion.
            assert_eq!(external.stats().writes, 0);

            // Cancel request 2 -> discarded, never flushed.
            store.discard_request_external_kv(owner, 2);
            // Normal finish request 1 -> pages 10 and 11 flush directly, page 12 excluded.
            store.flush_request_external_kv(owner, 1);

            let k10 = external.key_for(&test_page(10), "canonical", 4096);
            let k11 = external.key_for(&test_page(11), "canonical", 4096);
            let k12 = external.key_for(&test_page(12), "canonical", 4096);
            let k20 = external.key_for(&test_page(20), "canonical", 4096);
            let deadline = std::time::Instant::now() + Duration::from_secs(3);
            while !(external.exists_sync(&k10, 4096).unwrap() && external.exists_sync(&k11, 4096).unwrap()) {
                assert!(std::time::Instant::now() < deadline, "decode-finish direct flush did not complete");
                std::thread::sleep(Duration::from_millis(10));
            }
            assert!(!external.exists_sync(&k12, 4096).unwrap(), "partial tail page must not be flushed");
            assert!(!external.exists_sync(&k20, 4096).unwrap(), "cancelled request must not be flushed");
            assert!(external.stats().direct_writes >= 2);
        });
    }

    #[test]
    fn three_level_dedup_skips_local_read_hit_and_remote_pre_d2h() {
        omni_native_runtime::task::block_on(async {
            use crate::global_param::{
                local_transport::LocalTransport,
                replicas::{Location, ReplicaKey, ReplicaStore, StorageMedium},
            };

            let dir = tempfile::tempdir().unwrap();
            let mut cfg = test_config(dir.path(), Some("dedup_3lvl"));
            cfg.driver = ExternalKvDriver::Posix;
            cfg.storage_mode = ExternalKvStorageMode::Segment;
            cfg.write_policy = ExternalKvWritePolicy::OnRequestFinish;
            cfg.direct_device_passthrough = true;
            cfg.passthrough_slab_bytes = 256 * 1024;
            cfg.passthrough_slab_count = 2;

            let store_a = ExternalKvStore::open("ns".into(), cfg.clone()).unwrap();
            let transport = Arc::new(LocalTransport::default());
            let loc = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "tier0".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            let rkey = ReplicaKey { layout: "canonical".into(), location: loc.clone() };
            transport.register_location(loc, 8, 4096).unwrap();
            let replicas = Arc::new(ReplicaStore::new(transport.clone()));

            let p1 = test_page(101);
            let p2 = test_page(102);
            let l1 = replicas.initialize(&p1, &rkey, &[0x11u8; 4096]).await.unwrap();
            let l2 = replicas.initialize(&p2, &rkey, &[0x22u8; 4096]).await.unwrap();
            let k1 = store_a.key_for(&p1, "canonical", 4096);
            let k2 = store_a.key_for(&p2, "canonical", 4096);

            // First flush on Store A writes both pages.
            assert_eq!(
                store_a.try_enqueue_direct_bundles(
                    transport.clone(),
                    vec![
                        DirectWriteBundle { key: k1.clone(), total_bytes: 4096, leases: vec![replicas.acquire(&p1, &rkey).unwrap()] },
                        DirectWriteBundle { key: k2.clone(), total_bytes: 4096, leases: vec![replicas.acquire(&p2, &rkey).unwrap()] },
                    ],
                ),
                2
            );
            let deadline = std::time::Instant::now() + Duration::from_secs(3);
            while store_a.stats().direct_writes < 2 {
                assert!(std::time::Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(10));
            }

            // Level-1 dedup on Store A: re-enqueuing k1 skips synchronously in O(1).
            assert_eq!(
                store_a.try_enqueue_direct_bundles(
                    transport.clone(),
                    vec![DirectWriteBundle { key: k1.clone(), total_bytes: 4096, leases: vec![replicas.acquire(&p1, &rkey).unwrap()] }],
                ),
                0
            );
            assert_eq!(store_a.stats().dedup_local_skips, 1);

            // Store B has a cold local dedup cache on the SAME shared directory:
            // 1. Reading k1 warms Store B's Level-1 cache -> subsequent flush skips locally.
            // 2. Flushing k2 (never read locally) hits Level-2 pre-D2H remote check -> 0 writes!
            let store_b = ExternalKvStore::open("ns".into(), cfg).unwrap();
            assert_eq!(store_b.get_sync(&k1, 4096).unwrap(), Some(vec![0x11u8; 4096]));
            assert!(store_b.is_known_or_inflight(&k1));
            assert!(!store_b.is_known_or_inflight(&k2));

            assert_eq!(
                store_b.try_enqueue_direct_bundles(
                    transport.clone(),
                    vec![
                        DirectWriteBundle { key: k1.clone(), total_bytes: 4096, leases: vec![l1] },
                        DirectWriteBundle { key: k2.clone(), total_bytes: 4096, leases: vec![l2] },
                    ],
                ),
                1
            );
            let deadline = std::time::Instant::now() + Duration::from_secs(3);
            while store_b.stats().dedup_remote_skips < 1 {
                assert!(std::time::Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(10));
            }
            assert_eq!(store_b.stats().dedup_local_skips, 1);
            assert_eq!(store_b.stats().direct_writes, 0);
            assert_eq!(store_b.stats().writes, 0);
        });
    }

    #[test]
    fn direct_device_passthrough_write_and_restore_roundtrip_on_device_pool() {
        omni_native_runtime::task::block_on(async {
            use crate::{
                global_param::{
                    local_transport::LocalTransport,
                    replicas::{Location, ReplicaKey, ReplicaStore, StorageMedium},
                },
                memory::backends::device::tests::fake,
            };

            let dir = tempfile::tempdir().unwrap();
            let mut cfg = test_config(dir.path(), Some("direct_dev"));
            cfg.driver = ExternalKvDriver::Posix;
            cfg.storage_mode = ExternalKvStorageMode::Segment;
            cfg.write_policy = ExternalKvWritePolicy::OnPublish;
            cfg.direct_device_passthrough = true;
            cfg.passthrough_slab_bytes = 256 * 1024;
            cfg.passthrough_slab_count = 2;
            let external = ExternalKvStore::open("ns".into(), cfg).unwrap();

            let transport = Arc::new(LocalTransport::default());
            let dev_loc = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "gpu-hbm".into(),
                storage: StorageMedium::Device { device: 0 },
            };
            let dev_key = ReplicaKey { layout: "canonical".into(), location: dev_loc.clone() };
            transport
                .pools()
                .register(dev_loc.clone(), 16, 4096, || Ok(Box::new(fake(0, 16, 4096))))
                .unwrap();
            let store = Arc::new(ReplicaStore::new(transport.clone()));
            store.bind_external_kv(external.clone()).unwrap();

            let components = ["l0_k", "l0_v"];
            let mut rows = Vec::new();
            for (idx, comp) in components.iter().enumerate() {
                let page = PageIdentity {
                    parameter: "model:kv_cache".into(),
                    revision: "rev1".into(),
                    schema: "native-paged-v2".into(),
                    component: (*comp).into(),
                    page_id: 88,
                };
                let alloc = transport.allocate_replica(&dev_loc, 4096).unwrap();
                let payload = vec![(0xA0 + idx) as u8; 4096];
                assert!(matches!(transport.write_replica(&alloc, &payload), Completion::Complete));
                rows.push((page, dev_key.clone(), alloc));
            }
            let leases = store.adopt_completed(&rows, || {}).await.unwrap();
            drop(leases);

            let deadline = std::time::Instant::now() + Duration::from_secs(3);
            while external.stats().direct_writes < 1 {
                assert!(std::time::Instant::now() < deadline, "direct Device -> 3FS flush did not complete");
                std::thread::sleep(Duration::from_millis(10));
            }
            // Device leases must already be released so eviction succeeds cleanly.
            for (page, key, _) in &rows {
                store.evict(page, key).await.unwrap();
            }
            // Direct 3FS -> Slab -> Device H2D restore (zero Vec<u8> bounce).
            let restore_req: Vec<(PageIdentity, ReplicaKey, usize)> = rows
                .iter()
                .map(|(p, k, _)| (p.clone(), k.clone(), 4096))
                .collect();
            assert!(store.materialize_from_external_kv(&restore_req).await.unwrap());
            assert!(external.stats().direct_reads >= 1);
            for (idx, (page, key, _)) in rows.iter().enumerate() {
                let restored = store.acquire(page, key).unwrap();
                assert_eq!(restored.read().unwrap(), vec![(0xA0 + idx) as u8; 4096]);
            }
        });
    }

    #[test]
    fn three_fs_kvcache_c_bridge_roundtrip_check_read_write_and_already_exists_dedup() {
        let dir = tempfile::tempdir().unwrap();
        let c_src = dir.path().join("mock_kvcache_bridge.c");
        let so_path = dir.path().join("libmock_hf3fs_kvcache_c.so");
        let mock_code = r#"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { const uint8_t *key_ptr; size_t key_len; const uint8_t *root_ptr; size_t root_len; uint32_t depth; } CBlobKey;
typedef struct { CBlobKey key; void *buf_handle; uint64_t buf_offset; uint64_t buf_len; uint64_t data_length; } CReadReq;
typedef struct { CBlobKey key; void *buf_handle; uint64_t buf_offset; uint64_t buf_len; uint64_t data_length; } CWriteReq;
typedef struct { int32_t status; uint64_t data_length; } COpResult;
typedef struct { uint8_t *base; size_t size; } MockBuf;
typedef struct { uint8_t key[16]; uint8_t *data; uint64_t len; int used; } Slot;
typedef struct { Slot slots[64]; } MockTable;

int hf3fs_kvcache_c_init(void) { return 0; }
int hf3fs_kvcache_c_create_from_mgmtd(const char *p, int t, void **out) { (void)p; (void)t; *out = calloc(1, 8); return 0; }
int hf3fs_kvcache_c_create_in_memory(int n, void **out) { (void)n; *out = calloc(1, 8); return 0; }
void hf3fs_kvcache_c_destroy_client(void *c) { free(c); }
int hf3fs_kvcache_c_open_table(void *c, const char *name, void **out) { (void)c; (void)name; *out = calloc(1, sizeof(MockTable)); return 0; }
void hf3fs_kvcache_c_close_table(void *t) {
    MockTable *mt = (MockTable *)t;
    if (!mt) return;
    for (int i = 0; i < 64; ++i) free(mt->slots[i].data);
    free(mt);
}
int hf3fs_kvcache_c_register_io_buf(void *c, uint8_t *data, size_t size, int numa, void **out) {
    (void)c; (void)numa;
    MockBuf *b = (MockBuf *)malloc(sizeof(MockBuf));
    b->base = data; b->size = size; *out = b; return 0;
}
void hf3fs_kvcache_c_unregister_io_buf(void *b) { free(b); }
static Slot *find_slot(MockTable *mt, const CBlobKey *k) {
    for (int i = 0; i < 64; ++i) {
        if (mt->slots[i].used && k->key_len == 16 && memcmp(mt->slots[i].key, k->key_ptr, 16) == 0) return &mt->slots[i];
    }
    return NULL;
}
int hf3fs_kvcache_c_check(void *t, const CBlobKey *keys, size_t count, uint64_t to, COpResult *out) {
    (void)to; MockTable *mt = (MockTable *)t;
    for (size_t i = 0; i < count; ++i) {
        Slot *s = find_slot(mt, &keys[i]);
        out[i].status = s ? 0 : 1; out[i].data_length = s ? s->len : 0;
    }
    return 0;
}
int hf3fs_kvcache_c_write(void *t, const CWriteReq *reqs, size_t count, uint64_t to, COpResult *out) {
    (void)to; MockTable *mt = (MockTable *)t;
    for (size_t i = 0; i < count; ++i) {
        if (find_slot(mt, &reqs[i].key)) { out[i].status = 7030; out[i].data_length = 0; continue; }
        MockBuf *b = (MockBuf *)reqs[i].buf_handle;
        if (reqs[i].buf_offset + reqs[i].buf_len > b->size || reqs[i].buf_len < reqs[i].data_length) { out[i].status = -1; continue; }
        Slot *dst = NULL;
        for (int s = 0; s < 64; ++s) if (!mt->slots[s].used) { dst = &mt->slots[s]; break; }
        if (!dst) { out[i].status = -2; continue; }
        memcpy(dst->key, reqs[i].key.key_ptr, 16);
        dst->data = (uint8_t *)malloc((size_t)reqs[i].data_length);
        memcpy(dst->data, b->base + reqs[i].buf_offset, (size_t)reqs[i].data_length);
        dst->len = reqs[i].data_length; dst->used = 1;
        out[i].status = 0; out[i].data_length = reqs[i].data_length;
    }
    return 0;
}
int hf3fs_kvcache_c_read(void *t, const CReadReq *reqs, size_t count, uint64_t to, uint8_t mode, COpResult *out) {
    (void)to; (void)mode; MockTable *mt = (MockTable *)t;
    for (size_t i = 0; i < count; ++i) {
        Slot *s = find_slot(mt, &reqs[i].key);
        if (!s) { out[i].status = 1; out[i].data_length = 0; continue; }
        MockBuf *b = (MockBuf *)reqs[i].buf_handle;
        if (reqs[i].buf_offset + reqs[i].buf_len > b->size || reqs[i].data_length != s->len) { out[i].status = -1; continue; }
        memcpy(b->base + reqs[i].buf_offset, s->data, (size_t)s->len);
        out[i].status = 0; out[i].data_length = s->len;
    }
    return 0;
}
int hf3fs_kvcache_c_remove(void *t, const CBlobKey *keys, size_t count, uint64_t to, COpResult *out) {
    (void)to; MockTable *mt = (MockTable *)t;
    for (size_t i = 0; i < count; ++i) {
        Slot *s = find_slot(mt, &keys[i]);
        if (s) { free(s->data); s->data = NULL; s->used = 0; }
        out[i].status = 0; out[i].data_length = 0;
    }
    return 0;
}
"#;
        fs::write(&c_src, mock_code).unwrap();
        let status = std::process::Command::new("cc")
            .args(["-O2", "-shared", "-fPIC"])
            .arg(&c_src)
            .arg("-o")
            .arg(&so_path)
            .status();
        let Ok(st) = status else { return; };
        if !st.success() {
            panic!("failed to compile mock 3FS kvcache C bridge");
        }

        let mut cfg = test_config(dir.path(), Some("kvcache_mock"));
        cfg.driver = ExternalKvDriver::ThreeFsKvCache;
        cfg.kvcache_library = Some(so_path);
        cfg.kvcache_launcher_config = None;
        cfg.kvcache_table = "ds_v41".into();
        cfg.direct_device_passthrough = true;
        cfg.passthrough_slab_bytes = 256 * 1024;
        cfg.passthrough_slab_count = 2;
        cfg.touch_on_read = false;

        let store = ExternalKvStore::open("ns".into(), cfg).unwrap();
        assert!(store.stats().kvcache_active);
        assert!(store.stats().direct_passthrough_active);

        let key = store.key_for(&test_page(303), "canonical", 4096);
        let payload = vec![0x5Du8; 4096];
        assert!(!store.exists_sync(&key, 4096).unwrap());
        assert!(store.put_sync(&key, &payload).unwrap());
        // Duplicate write receives 7030 (kBlobAlreadyExists) and is treated as a safe skip.
        assert!(!store.put_sync(&key, &payload).unwrap());
        assert!(store.stats().dedup_remote_skips >= 1);
        assert!(store.exists_sync(&key, 4096).unwrap());
        assert_eq!(store.get_sync(&key, 4096).unwrap(), Some(payload));
    }

    /// Real H20 GPU + real NVMe (`/tmp`) end-to-end verification and throughput
    /// benchmark covering:
    /// 1. Local SSD (`PackedFileVolume`) GPU <-> NVMe with O_DIRECT + io_uring + OS-aligned waves
    /// 2. `ExternalKvStore`: Object vs Segment vs Direct GPU Passthrough (`cuMemHostRegister_v2`)
    /// 3. 3-level dedup latency (Level-1 local skip & Level-2 pre-D2H remote skip)
    #[test]
    #[ignore]
    fn hardware_h20_gpu_nvme_ssd_and_external_kv_benchmark() {
        omni_native_runtime::task::block_on(async {
            use crate::{
                global_param::{
                    local_transport::LocalTransport,
                    replicas::{Location, ReplicaKey, ReplicaStore, StorageMedium},
                },
                memory::{FileDurability, MemoryPools, PackedFileVolume},
            };

            // --- Part 1: Local SSD PackedFileVolume <-> Real CUDA GPU 0 on /tmp NVMe ---
            let ssd_dir = tempfile::tempdir_in("/tmp").unwrap();
            let page_bytes = 256 * 1024; // 256 KiB per component (typical KV layer page)
            let comps = 8usize;          // 2 MiB per logical page
            let slots = 128usize;        // 256 MiB total working set
            let total_bytes = slots * comps * page_bytes;
            let comp_sizes = vec![page_bytes; comps];
            let (vol, offsets) = PackedFileVolume::new(
                &[ssd_dir.path().to_path_buf()],
                slots,
                &comp_sizes,
                FileDurability::Buffered,
            )
            .unwrap();
            let pools = MemoryPools::default();
            let mut gpu_allocs = Vec::with_capacity(slots * comps);
            let mut ssd_allocs = Vec::with_capacity(slots * comps);
            let pattern: Vec<u8> = (0..page_bytes).map(|i| ((i * 31 + 17) & 0xff) as u8).collect();
            for c in 0..comps {
                let gloc = Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: format!("gpu_c{c}"),
                    storage: StorageMedium::Device { device: 0 },
                };
                let floc = Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: format!("ssd_c{c}"),
                    storage: StorageMedium::File { volume: "nvme".into() },
                };
                pools.register_device(gloc.clone(), slots, page_bytes).unwrap();
                pools.register_packed_file_pool(floc.clone(), slots, page_bytes, Arc::clone(&vol), offsets[c]).unwrap();
                let ga = pools.allocate_batch(&gloc, page_bytes, slots).unwrap();
                let fa = pools.allocate_batch(&floc, page_bytes, slots).unwrap();
                for alloc in &ga {
                    assert!(matches!(pools.write(alloc, &pattern), Completion::Complete));
                }
                gpu_allocs.extend(ga);
                ssd_allocs.extend(fa);
            }
            let down_pairs: Vec<_> = gpu_allocs.iter().cloned().zip(ssd_allocs.iter().cloned()).collect();
            let up_pairs: Vec<_> = ssd_allocs.iter().cloned().zip(gpu_allocs.iter().cloned()).collect();
            // Warmup + measure GPU -> NVMe SSD offload
            assert!(matches!(pools.copy_batch_async(&down_pairs).await, Completion::Complete));
            let t0 = std::time::Instant::now();
            assert!(matches!(pools.copy_batch_async(&down_pairs).await, Completion::Complete));
            let d2s_s = t0.elapsed().as_secs_f64();
            // Measure NVMe SSD -> GPU restore
            let t1 = std::time::Instant::now();
            assert!(matches!(pools.copy_batch_async(&up_pairs).await, Completion::Complete));
            let s2d_s = t1.elapsed().as_secs_f64();
            assert_eq!(pools.read(&gpu_allocs[0]).unwrap(), pattern);
            assert_eq!(pools.read(gpu_allocs.last().unwrap()).unwrap(), pattern);
            eprintln!(
                "[BENCH:LocalSSD] total_mib={:.1} GPU->SSD={:.2} GiB/s ({:.1}ms) SSD->GPU={:.2} GiB/s ({:.1}ms) io_uring={}",
                total_bytes as f64 / (1024.0 * 1024.0),
                (total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) / d2s_s,
                d2s_s * 1000.0,
                (total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) / s2d_s,
                s2d_s * 1000.0,
                crate::memory::backends::io_uring::is_available(),
            );

            // --- Part 2: ExternalKv Real H20 GPU -> NVMe (/tmp) Modes Comparison ---
            let ext_pages = 64usize;     // 64 logical pages x 4 comps x 512 KiB = 128 MiB
            let ext_comps = 4usize;
            let ext_comp_bytes = 512 * 1024;
            let ext_total_bytes = ext_pages * ext_comps * ext_comp_bytes;
            let ext_pattern: Vec<u8> = (0..ext_comp_bytes).map(|i| ((i * 13 + 5) & 0xff) as u8).collect();

            for (label, mode, direct) in [
                ("object_staged", ExternalKvStorageMode::Object, false),
                ("segment_staged", ExternalKvStorageMode::Segment, false),
                ("segment_direct_gpu", ExternalKvStorageMode::Segment, true),
            ] {
                let ext_dir = tempfile::tempdir_in("/tmp").unwrap();
                let mut cfg = test_config(ext_dir.path(), Some(label));
                cfg.driver = ExternalKvDriver::Posix;
                cfg.storage_mode = mode;
                cfg.segment_bytes = 256 * 1024 * 1024;
                cfg.write_policy = ExternalKvWritePolicy::OnRequestFinish;
                cfg.write_workers = 4;
                cfg.write_queue_capacity = 256;
                cfg.direct_device_passthrough = direct;
                cfg.passthrough_slab_bytes = 64 * 1024 * 1024;
                cfg.passthrough_slab_count = 4;
                let external = ExternalKvStore::open_with_device(
                    "bench-ns".into(),
                    cfg.clone(),
                    Some((DeviceKind::Cuda, 0)),
                )
                .unwrap();

                let transport = Arc::new(LocalTransport::default());
                let gpu_loc = Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "gpu0".into(),
                    storage: StorageMedium::Device { device: 0 },
                };
                // Register extra capacity so materialize_from_external_kv 25% reserve check passes.
                let total_slots = ext_pages * ext_comps * 2;
                transport.register_device_location(gpu_loc.clone(), total_slots, ext_comp_bytes).unwrap();
                let rkey = ReplicaKey { layout: "canonical".into(), location: gpu_loc.clone() };
                let store = Arc::new(ReplicaStore::new(transport.clone()));
                store.bind_external_kv(external.clone()).unwrap();

                let mut rows = Vec::with_capacity(ext_pages * ext_comps);
                for pid in 0..ext_pages as u64 {
                    for c in 0..ext_comps {
                        let page = PageIdentity {
                            parameter: "bench:kv".into(),
                            revision: "r1".into(),
                            schema: "s1".into(),
                            component: format!("l{c}_kv").into(),
                            page_id: pid,
                        };
                        let alloc = transport.allocate_replica(&gpu_loc, ext_comp_bytes).unwrap();
                        assert!(matches!(transport.write_replica(&alloc, &ext_pattern), Completion::Complete));
                        rows.push((page, rkey.clone(), alloc));
                    }
                }
                let leases = store.adopt_completed(&rows, || {}).await.unwrap();
                drop(leases);

                let owner = crate::lifecycle::OwnerToken { epoch: 1, id: 1 };
                store.record_request_external_kv_candidates(owner, 1, &rows, &std::collections::HashSet::new());
                let tw = std::time::Instant::now();
                store.flush_request_external_kv(owner, 1);
                let deadline = std::time::Instant::now() + Duration::from_secs(30);
                while (external.stats().writes as usize) < ext_pages {
                    assert!(std::time::Instant::now() < deadline, "{label} write timeout: {:?}", external.stats());
                    std::thread::sleep(Duration::from_millis(2));
                }
                let write_s = tw.elapsed().as_secs_f64();

                // Level-1 dedup timing: re-flushing the exact same 64 pages skips in microseconds.
                store.record_request_external_kv_candidates(owner, 2, &rows, &std::collections::HashSet::new());
                let td = std::time::Instant::now();
                store.flush_request_external_kv(owner, 2);
                let dedup_ms = td.elapsed().as_secs_f64() * 1000.0;

                // Evict all pages from GPU, then measure restore back into GPU HBM.
                for (page, key, _) in &rows {
                    store.evict(page, key).await.unwrap();
                }
                let restore_req: Vec<(PageIdentity, ReplicaKey, usize)> = rows
                    .iter()
                    .map(|(p, k, _)| (p.clone(), k.clone(), ext_comp_bytes))
                    .collect();
                let tr = std::time::Instant::now();
                assert!(store.materialize_from_external_kv(&restore_req).await.unwrap());
                let read_s = tr.elapsed().as_secs_f64();

                let check_lease = store.acquire(&rows[0].0, &rows[0].1).unwrap();
                assert_eq!(check_lease.read().unwrap(), ext_pattern);
                let check_last = store.acquire(&rows.last().unwrap().0, &rows.last().unwrap().1).unwrap();
                assert_eq!(check_last.read().unwrap(), ext_pattern);
                let stats = external.stats();
                eprintln!(
                    "[BENCH:ExternalKv:{label}] total_mib={:.1} write={:.2} GiB/s ({:.1}ms) restore={:.2} GiB/s ({:.1}ms) dedup_l1={:.3}ms direct_w={} direct_r={} l1_skips={}",
                    ext_total_bytes as f64 / (1024.0 * 1024.0),
                    (ext_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) / write_s,
                    write_s * 1000.0,
                    (ext_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) / read_s,
                    read_s * 1000.0,
                    dedup_ms,
                    stats.direct_writes,
                    stats.direct_reads,
                    stats.dedup_local_skips,
                );
                external.shutdown();
            }
        });
    }
}
