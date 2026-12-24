//! Authoritative operational limits and default runtime bounds for `global_param`
//! and its service-layer PD/preload/peer subsystems.
//!
//! Rules:
//! - Keep operational bounds centralized here with explicit functional semantics;
//!   do not scatter ad-hoc `const` hyperparameters across submodules.
//! - Reuse an existing domain bound whenever semantics match rather than adding
//!   a new constant.

use std::time::Duration;

/// Canonical Wave, Batch & Inventory Bounds
/// Standard local page-wave size (slot copy, publication batch, cooperative read,
/// descriptor block, scheduler dispatch wave, and watermark offload batch cap).
pub const DEFAULT_PAGE_WAVE: usize = 128;
/// Standard wire/command batch size (Redis Lua directory commands, batched RPC
/// items, preload frames, staged production stages, and prefix discovery waves).
pub const DEFAULT_WIRE_BATCH_ROWS: usize = 256;
/// Standard bounded per-daemon inventory limit (atomic eviction/withdrawal rows,
/// directory sync cycle, live request subscriptions, host inventory, publication
/// lanes/allocations).
pub const DEFAULT_INVENTORY_LIMIT: usize = 4096;
/// Standard bounded per-daemon table/index cap (sessions, transfer records,
/// component layouts, publication extents/batch producers, PeerSession pages,
/// inactive macro template/checkpoint caches).
pub const DEFAULT_TABLE_LIMIT: usize = 65_536;
/// Maximum operations per request scope and consistency domains per publication context.
pub const REQUEST_OPERATION_LIMIT: usize = 16_384;
/// Maximum flattened geometry rows in a single publication plan.
pub const MAX_PUBLICATION_GEOMETRY_ROWS: usize = 1_048_576;
/// Batch size for inline released-subscription / host reclamation under inventory pressure.
pub const SUBSCRIPTION_RECLAIM_BATCH: usize = 64;

/// Retry Backoff & Polling Cadence
/// Initial exponential retry backoff (ms) for transient tier/discovery/preload waits.
pub const RETRY_BACKOFF_INITIAL_MS: u64 = 10;
/// Maximum exponential retry backoff (ms) for transient tier/discovery/preload waits.
pub const RETRY_BACKOFF_MAX_MS: u64 = 1000;
/// Fast idle poll interval for active preload source/receiver loops.
pub const FAST_POLL_INTERVAL: Duration = Duration::from_millis(20);
/// Maintenance sweep and transient-removal wait cadence.
pub const MAINTENANCE_POLL_INTERVAL: Duration = Duration::from_millis(50);
/// Retry delay when a preload receiver observes transient remote busy.
pub const PRELOAD_REMOTE_BUSY_RETRY: Duration = Duration::from_millis(100);
/// Recovery metadata poll interval for sequence-schema preload subscribers.
pub const RECOVERY_POLL_INTERVAL: Duration = Duration::from_millis(250);

/// Metadata Wire Framing & Caches
/// Soft byte budget per Redis pipeline wave for regular metadata commands.
pub const MAX_METADATA_PIPELINE_BYTES: usize = 8 * 1024 * 1024;
/// Hard byte cap for one atomic joint session/checkpoint CAS payload.
pub const MAX_METADATA_ATOMIC_COMMAND_BYTES: usize = 64 * 1024 * 1024;
/// Fragment size when chunking oversized joint CAS payloads into Redis.
pub const METADATA_FRAGMENT_BYTES: usize = 1024 * 1024;
/// Upload batch byte quantum for staging chunked joint CAS fragments.
pub const METADATA_UPLOAD_CHUNK_BYTES: usize = 4 * 1024 * 1024;
/// Maximum remote RPC request frame size on the trusted peer channel.
pub const REMOTE_REQUEST_FRAME_BYTES: usize = 4 * 1024 * 1024;
/// Maximum inbound preload control frame size.
pub const PRELOAD_CONTROL_FRAME_BYTES: usize = 1024 * 1024;
/// Byte budget per outbound preload data/descriptor frame.
pub const PRELOAD_OUTPUT_FRAME_BYTES: usize = 512 * 1024;
/// Maximum preload acknowledgement line size.
pub const PRELOAD_ACK_FRAME_BYTES: usize = 16 * 1024;
/// Maximum byte length for a preload session identity.
pub const PRELOAD_SESSION_NAME_LIMIT: usize = 256;
/// Bounded FIFO/LRU cache capacity for replicated session states and retained
/// retired checkpoint manifest documents in Redis.
pub const SESSION_PUBLICATION_CACHE_SESSIONS: usize = 256;
/// Bounded LRU capacity for content-addressed sparse checkpoint manifests in
/// Redis (`checkpoint_content`), kept separate from per-request retired session
/// manifests so active shared prefixes are not prematurely pruned under churn.
pub const CONTENT_CHECKPOINT_CACHE_KEYS: usize = 4096;
/// Bounded in-memory LRU cache of verified content-addressed checkpoint
/// manifests so restore-to-publish lineage seeding never races with Redis pruning.
pub const CONTENT_CHECKPOINT_LOCAL_CACHE: usize = 512;
/// Maximum queued preload batches or staged waves per subscription mailbox.
pub const PRELOAD_MAX_QUEUED_BATCHES: usize = 1024;
/// Maximum pages exported per single remote-read descriptor response.
pub const REMOTE_SOURCE_MAX_PAGES: usize = 1024;
/// Default short TTL for Entry-side logical hot-page (`:gb:`) advisory cache
/// reads in `query_logical_hot_pages`, eliminating redundant Redis RTTs on
/// hot shared macro prefixes (`0` disables hot-read caching).
pub const LOGICAL_HOT_CACHE_TTL: Duration = Duration::from_millis(500);
/// Upper bound (ms) on `OMNI_FLOW_LOGICAL_HOT_CACHE_TTL_MS`.
pub const MAX_LOGICAL_HOT_CACHE_TTL_MS: u64 = 10_000;
/// Maximum complete macro-block template hints carried by a single preload update version.
pub const PRELOAD_MAX_MACRO_BLOCKS_PER_UPDATE: usize = 512;
/// Maximum fine-page IDs inside a single preload `MacroBlockHint`.
pub const PRELOAD_MAX_FINE_PAGES_PER_MACRO_BLOCK: usize = 256;
/// Fixed power-of-two Redis hash bucket count for optional `{kv_prefix}:mbckpt:<bucket_hex>`
/// macro-page SWA/Linear state endpoint lists (zero keys for pure Full-Attention models).
pub const MACRO_STATE_BUCKET_COUNT: usize = 256;
/// Maximum macro boundary IDs queried in one batched Meta Server `:mbckpt:` lookup.
pub const MACRO_STATE_QUERY_MAX_BLOCKS: usize = 256;
/// Maximum content-addressed checkpoint records written per publication commit.
pub const MACRO_STATE_CONTENT_MAX_RECORDS_PER_PUBLISH: usize = 64;

/// Reclaim, Watermark Tiering & Cold Restore
/// Maximum distinct physical pool groups reclaimed concurrently.
pub const RECLAIM_MAX_PARALLEL_GROUPS: usize = 16;
/// Maximum concurrent aligned-slot retirements per reclaim group.
pub const RECLAIM_MAX_RETIREMENT_WIDTH: usize = 8;
/// Extra free-slot headroom targeted above immediate deficit during reclaim.
pub const RECLAIM_HEADROOM_MAX_PAGES: usize = 4;
/// Minimum interval between repeated hotness timestamp touches on prefix/macro nodes.
pub const RECLAIM_HOTNESS_TOUCH_THROTTLE: Duration = Duration::from_millis(1);
/// Pages reclaimed per attempt when restoring cold pages from external KV (3FS).
pub const EXTERNAL_KV_RECLAIM_PAGES: usize = 4;
/// Quiet window after active foreground references drop before soft watermark runs.
pub const TIER_FOREGROUND_QUIET_WINDOW: Duration = Duration::from_millis(500);
/// Quiet window after foreground RPC dispatch across forward-preparation gaps.
pub const TIER_RPC_ACTIVITY_QUIET_WINDOW: Duration = Duration::from_secs(2);
/// Default demand-offload timeout (ms) before a capacity-blocked tier stops
/// waiting on slow/stalled downstream offloads and falls back to direct
/// tail-first / prefix-closure eviction to protect foreground latency.
/// `0` disables timeout fallback (wait indefinitely for downstream offload).
pub const DEFAULT_OFFLOAD_EVICTION_TIMEOUT_MS: u64 = 5_000;
/// Upper bound (ms) on caller-configured demand-offload eviction timeout.
pub const MAX_OFFLOAD_EVICTION_TIMEOUT_MS: u64 = 600_000;

/// Lifecycle Timeouts, PD Handoff & Trusted Peer Concurrency
/// Maximum priority-aging ceiling (ms) for queued transfer jobs.
pub const MAX_TRANSFER_AGING_MS: u64 = 60_000;
/// Upper bound (seconds) on caller-specified transfer queue timeouts.
pub const MAX_TRANSFER_QUEUE_TIMEOUT_SECS: u64 = 600;
/// Inactivity TTL between consecutive waves of a layer-wise staged preload
/// stream (both source-side staged exports and receiver-side uncommitted
/// reservations); refreshed on every arriving wave.
pub const STAGED_STREAM_IDLE_TTL: Duration = Duration::from_secs(3);
/// Default grace TTL protecting newly published Prefill pages against local
/// watermark eviction until downstream Decode consumes or adopts them.
pub const HANDOFF_PROTECTION_TTL: Duration = Duration::from_secs(15);
/// Bounded drain wait for in-flight preload deliveries during verified request release.
pub const PRELOAD_DELIVERY_DRAIN_TIMEOUT: Duration = Duration::from_secs(25);
/// Retention TTL for pre-publish staged export records awaiting their terminal
/// `protect_handoff_pages` match.
pub const PRE_EXPORTED_STAGED_TTL: Duration = Duration::from_secs(30);
/// Default collection/idle timeout for an open preload receiver stream.
pub const PRELOAD_DEFAULT_IDLE_TIMEOUT: Duration = Duration::from_secs(300);
/// Maximum concurrent fire-and-forget `AckHandoffExported` background RPCs
/// dispatched per daemon so unreachable peers cannot pile up unbounded tasks.
pub const HANDOFF_ACK_MAX_INFLIGHT: usize = 64;
/// Maximum idle keep-alive control TCP connections cached per remote MM peer.
pub const PEER_CONTROL_POOL_MAX_IDLE_PER_PEER: usize = 16;
/// Idle timeout before closing a pooled peer control connection.
pub const PEER_CONTROL_KEEPALIVE_IDLE: Duration = Duration::from_secs(30);
/// Maximum concurrent peer `Ping` probes during periodic PeerSession sweeps.
pub const PEER_SESSION_PING_CONCURRENCY: usize = 16;
/// Default lease TTL (ms) for a PeerSession hold.
pub const PEER_SESSION_DEFAULT_TTL_MS: u64 = 60_000;
/// Minimum caller-configurable PeerSession TTL (ms).
pub const PEER_SESSION_MIN_TTL_MS: u64 = 100;
/// Maximum caller-configurable PeerSession TTL (ms).
pub const PEER_SESSION_MAX_TTL_MS: u64 = 86_400_000;
/// Maximum peer MM endpoints participating in one PeerSession.
pub const PEER_SESSION_MAX_PEERS: usize = 64;
/// Maximum wall-clock wait for a single PeerSession remote RDMA read.
pub const PEER_REMOTE_READ_TIMEOUT: Duration = Duration::from_secs(60);
/// Default capacity-wait budget before a PeerSession allocation reports busy.
pub const PEER_DEFAULT_ALLOCATION_WAIT: Duration = Duration::from_millis(1000);
/// Hard upper bound on remote MM peers probed during a sub-macro fallback
/// lookup (`live_mm_endpoints`), preventing cluster-wide RPC broadcast storms.
pub const PEER_FALLBACK_LOOKUP_MAX_PEERS: usize = 32;
/// Peer chunk width probed per round during bounded fallback lookup so
/// discovery early-stops as soon as all missing pages are covered.
pub const PEER_FALLBACK_LOOKUP_WAVE_PEERS: usize = 8;

/// Sequence & Checkpoint Protocol Bounds
/// Maximum pages in a single sequence KV/checkpoint request or publication.
pub const MAX_SEQUENCE_PAGES: usize = 65_536;
/// Maximum input token hash rows accepted in one sequence boundary derivation.
pub const MAX_SEQUENCE_INPUT_HASHES: usize = 16_777_216;
/// Maximum distinct sparse checkpoint fields per session/model.
pub const MAX_CHECKPOINT_FIELDS: usize = 64;
/// Maximum bounded producer slots held simultaneously per stream.
pub const MAX_BOUNDED_PRODUCER_SLOTS: usize = 256;
/// Maximum items carried in one native producer seal frame.
pub const MAX_SEAL_FRAME_ITEMS: usize = 256;
/// Maximum total pages sealed in one native producer seal frame.
pub const MAX_SEAL_FRAME_PAGES: usize = 65_536;
