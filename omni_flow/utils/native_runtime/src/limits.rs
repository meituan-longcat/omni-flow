//! Centralized runtime bounds, transport keepalive defaults, worker pool
//! defaults, and cross-crate wire/environment markers shared across OmniFlow
//! native crates.

use std::time::Duration;

/// Shared bound for native service and framed control messages.
pub const DEFAULT_MAX_FRAME_BYTES: usize = 32 * 1024 * 1024;

/// Wire marker identifying native transport-adapter payloads across control,
/// data, compute, and example crates.
pub const TRANSPORT_ADAPTER_TAG: &str = "__omni_transport_adapter_v1__";

/// Native executor / callback worker pool defaults.
pub const NATIVE_FUTURE_WORKERS: usize = 8;
pub const MAX_DEFAULT_NATIVE_FUTURE_WORKERS: usize = 16;
pub const MAX_CONFIGURED_NATIVE_FUTURE_WORKERS: usize = 64;
pub const CALLBACK_COMPLETION_WORKERS: usize = 4;

/// Consecutive resumed-job preference streak before yielding to fresh jobs.
pub const FAIR_QUEUE_RESUMED_STREAK_LIMIT: usize = 4;

/// Bounded OS TCP keepalive and user timeout defaults.
pub const DEFAULT_KEEPALIVE_IDLE_SECS: u32 = 10;
pub const DEFAULT_KEEPALIVE_INTERVAL_SECS: u32 = 3;
pub const DEFAULT_KEEPALIVE_COUNT: u32 = 5;
pub const DEFAULT_TCP_USER_TIMEOUT_MS: u32 = 30_000;

/// Maximum idle reuse window for pooled framed Unix-socket connections.
pub const FRAMED_POOL_MAX_IDLE_REUSE_TTL: Duration = Duration::from_millis(150);

/// Media-scope streaming chunk and batch import bounds.
pub const MEDIA_SCOPE_CHUNK_BYTES: usize = 2 * 1024 * 1024;
pub const MEDIA_SCOPE_IMPORT_BATCH: usize = 64;

/// Inline payload threshold for single-round Gloo allgather agreements.
pub const TORCH_COLLECTIVE_INLINE_GATHER_BYTES: usize = 4096;

/// KeyedGate bounds preventing unbounded key/waiter memory growth.
pub const KEYED_GATE_MAX_KEY_LEN: usize = 4096;
pub const KEYED_GATE_MAX_ENTRIES: usize = 65_536;
pub const KEYED_GATE_MAX_PENDING: usize = 65_536;

/// Deployment process-fence environment variables and directory marker.
pub const DEPLOY_PROCESS_OWNER_ENV_PREFIX: &[u8] = b"OMNI_FLOW_DEPLOY_PROCESS_OWNER=";
pub const DEPLOY_PROCESS_DIRECTORY_ENV_PREFIX: &[u8] = b"OMNI_FLOW_DEPLOY_PROCESS_DIRECTORY=";
pub const DEPLOY_PROCESS_OWNER_MARKER: &str = ".omni-deploy-owner";

/// Shared live telemetry metric key tracking in-flight uncached prefill tokens
/// exported by Compute roles and consumed by Control Flow cache-aware routing.
pub const INFLIGHT_UNCACHED_TOKENS_METRIC: &str = "inflight_uncached_tokens";

/// Shared hint key carried inside `cache_affinity_hints` to trigger
/// opportunistic non-blocking KV prefix prefetch at inbound arrival before
/// diamond `activate_by_count` joins complete.
pub const EARLY_KV_PREFETCH_HINT_KEY: &str = "early_kv_prefetch";
