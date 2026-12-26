//! Centralized Control Flow runtime hyperparameters, capacities, timeouts,
//! TTLs, sharding counts, and backpressure/telemetry defaults.
//!
//! Keeping all tuning constants in one module makes capacity and latency
//! tradeoffs auditable without scattering magic numbers across subsystems.

/// Shared concurrency sharding and bounded lane defaults reused across domains.
pub const DEFAULT_CONCURRENCY_SHARDS: usize = 16;
pub const DEFAULT_BOUNDED_LANE_CAPACITY: usize = 4096;
pub const DEFAULT_CANCEL_RETENTION_TTL_S: u64 = 300;

/// Execution engine defaults (`src/execution/engine/`).
pub mod engine {
    pub const DEFAULT_MIN_WORKERS: usize = 4;
    pub const DEFAULT_MAX_WORKERS: usize = 32;
    pub const DEFAULT_MAX_PENDING_ACTIVATIONS: usize = super::DEFAULT_BOUNDED_LANE_CAPACITY;
    pub const DEFAULT_MAX_PENDING_CONTROLS: usize = 256;
    pub const DEFAULT_MAX_WORK_ITEMS: usize = 100_000;
    pub const CONTEXT_SHARDS: usize = super::DEFAULT_CONCURRENCY_SHARDS;
    pub const NODE_RUNTIME_PARTITIONS: usize = 64;
    pub const REMOTE_CONTEXT_IDLE_TTL_SEC: f64 = 30.0;
    pub const REMOTE_CONTEXT_HARD_ORPHAN_TTL_SEC: f64 = 1800.0;
}

/// Transport & ZMQ/HTTP RPC defaults (`src/transport/`).
pub mod transport {
    pub const ROUTE_SHARDS: usize = super::DEFAULT_CONCURRENCY_SHARDS;
    pub const INFLIGHT_SHARDS: usize = super::DEFAULT_CONCURRENCY_SHARDS;
    pub const HANDLER_FLIGHT_SHARDS: usize = super::DEFAULT_CONCURRENCY_SHARDS;
    pub const DEFAULT_DELIVERY_ATTEMPT_TIMEOUT_S: f64 = 3.0;
    pub const RPC_CLIENT_MAX_WIRE_BATCH: usize = 32;
    pub const RPC_CLIENT_MAX_IDLE_PEERS: usize = 512;
    pub const RPC_CLIENT_DIAGNOSTICS_LIMIT: usize = 16_384;
    pub const RPC_SERVER_MAX_PRIORITY_STREAK: usize = 4;
    pub const RPC_SERVER_PRIORITY_RESERVE_MIN: usize = 64;
    pub const RPC_SERVER_PRIORITY_RESERVE_DIVISOR: usize = 8;
    pub const HTTP_INLINE_JSON_PARSE_LIMIT_BYTES: usize = 4096;
    pub const HTTP_KEEPALIVE_HEADER_TIMEOUT_S: u64 = 3630;
}

/// Role admission, backpressure, cancellation, and scope defaults (`src/roles/`).
pub mod roles {
    pub const DEFAULT_AUTO_RUNNING_REQUESTS: i64 = 16;
    pub const BACKPRESSURE_POLL_INTERVAL_MS: f64 = 5.0;
    pub const BACKPRESSURE_WARN_AFTER_MS: f64 = 5000.0;
    pub const BACKPRESSURE_WARN_INTERVAL_MS: f64 = 5000.0;
    pub const BACKPRESSURE_WAITER_TTL_MS: u64 = 1500;
    pub const BACKPRESSURE_WAITER_MAX_ENTRIES: usize = super::DEFAULT_BOUNDED_LANE_CAPACITY;
    pub const CANCEL_MAX_CONCURRENT_HOOKS: usize = 32;
    pub const CANCEL_KEYED_LANE_CAPACITY: usize = super::DEFAULT_BOUNDED_LANE_CAPACITY;
    pub const CANCEL_ACTIVE_CACHE_MS: f64 = 20.0;
    pub const CANCEL_CACHE_TTL_S: f64 = super::DEFAULT_CANCEL_RETENTION_TTL_S as f64;
    pub const CANCEL_CACHE_LIMIT: usize = super::DEFAULT_BOUNDED_LANE_CAPACITY;
    pub const CANCEL_ENDPOINT_DRAIN_EXPIRE_S: u64 = super::DEFAULT_CANCEL_RETENTION_TTL_S;
    pub const CANCEL_MARK_TTL_S: i64 = super::DEFAULT_CANCEL_RETENTION_TTL_S as i64;
    pub const CANCEL_RESIDENT_ROUTE_TTL_S: i64 = 1800;
    pub const CANCEL_PHYSICAL_DRAIN_MIN_TIMEOUT_S: f64 = 1.0;
    pub const CANCEL_PHYSICAL_DRAIN_MAX_TIMEOUT_S: f64 = 60.0;
    pub const CANCEL_HOOK_SLOT_ACQUIRE_TIMEOUT_S: f64 = 15.0;
    pub const CANCEL_REMOTE_PROBE_INTERVAL_MS: u64 = 500;
}

/// Discovery, scheduling, and dynamic conversion defaults (`src/discovery/`).
pub mod discovery {
    pub const ROLE_KEY_TTL_FLOOR_S: i64 = 8;
    pub const SENTINEL_ROLE_KEY_TTL_FLOOR_S: i64 = 30;
    pub const ROLE_HEALTHY_TIMEOUT_FLOOR_S: f64 = 0.5;
    pub const SENTINEL_ROLE_HEALTHY_TIMEOUT_FLOOR_S: f64 = 15.0;
    pub const REDIS_DEFAULT_MAX_CONNECTIONS: i64 = 64;
    pub const REDIS_SCAN_MAX_ITERATIONS: usize = 10_000;
    pub const CANCEL_COMMAND_LANE_CAPACITY: usize = super::DEFAULT_BOUNDED_LANE_CAPACITY;
    pub const REGISTRY_PIPELINE_BATCH: usize = 128;
    pub const SYSTEM_PROMPT_HASH_MAX_BYTES: usize = 16 * 1024;
    pub const SCHEDULING_LOAD_REPORT_INTERVAL_MS: u64 = 250;
    pub const SCHEDULING_LOAD_REPORT_MAX_INTERVAL_MS: u64 = 60_000;
    pub const SCHEDULING_DEFAULT_SESSION_TTL_S: u64 = 300;
    pub const PREFIX_AFFINITY_TTL_S: u64 = 600;
    pub const PREFIX_AFFINITY_MAX_REPLICAS: usize = 16;
    pub const PREFIX_AFFINITY_PROBE_TIMEOUT_MS: u64 = 20;
    pub const PREFIX_AFFINITY_MAX_LOAD_SKEW: usize = 2;
    pub const PREFIX_AFFINITY_LOCAL_CACHE_TTL_MS: u64 = 3_000;
    pub const PREFIX_AFFINITY_WRITE_THROTTLE_MS: u64 = 30_000;
    pub const PREFIX_AFFINITY_LOCAL_CACHE_CAPACITY: usize = 1024;
    pub const BALANCE_AFFINITY_WEIGHT: f64 = 0.65;
    pub const BALANCE_LOAD_WEIGHT: f64 = 0.35;
    pub const BALANCE_TOKEN_LOAD_WEIGHT: f64 = 0.75;
    pub const BALANCE_DEVICE_TIER_WEIGHT: f64 = 1.0;
    pub const BALANCE_HOST_TIER_WEIGHT: f64 = 0.6;
    pub const BALANCE_COLOCATION_BONUS: f64 = 0.15;
    pub const CACHE_AFFINITY_TOP_K: usize =
        omni_flow_data_flow_v2::global_param::metadata::redis::DEFAULT_CACHE_AFFINITY_TOP_K;
    pub const CACHE_AFFINITY_PROBE_TIMEOUT_MS: u64 =
        omni_flow_data_flow_v2::global_param::metadata::redis::DEFAULT_CACHE_AFFINITY_TIMEOUT_MS;
    pub const CACHE_ROUTE_PROBE_TIMEOUT_MS: u64 = 25;
    pub const CACHE_ROUTE_DEFAULT_PAGE_TOKENS: usize = 128;
    pub const CACHE_SHORT_MAX_UNCACHED_TOKENS: usize = 8192;
    pub const CACHE_WARM_HIT_RATIO_THRESHOLD: f64 = 0.70;
    pub const RESOURCE_QUIET_PERIOD_S: u64 = 300;
    pub const RESOURCE_QUIET_PERIOD_MS: u64 = RESOURCE_QUIET_PERIOD_S * 1000;
    pub const RESOURCE_RECEIVER_MAX_TRANSIENT_ERRORS: u32 = 20;
    pub const RESOURCE_RECEIVER_POLL_INTERVAL_MS: u64 = 250;
    pub const CLUSTER_SCHEDULER_POOL_SIZE: usize = 4;
    pub const CLUSTER_SCHEDULER_MIN_LEASE_TTL_MS: u64 = 1000;
    pub const CLUSTER_SCHEDULER_MIN_NODE_TTL_S: u64 = 5;
}

/// Observability, timeline, profiler, and resource monitor defaults (`src/observability/`).
pub mod observability {
    pub const RECORDER_ACTIVE_SHARDS: usize = super::DEFAULT_CONCURRENCY_SHARDS;
    pub const PROBE_MAX_ARRIVALS: usize = 8192;
    pub const PROFILER_MAX_RETIRED_SESSIONS: usize = super::DEFAULT_BOUNDED_LANE_CAPACITY;
    pub const REQUEST_TRACE_DEFAULT_MAX_TRACES: usize = 128;
    pub const REQUEST_TRACE_DEFAULT_MAX_SPANS: usize = 8192;
    pub const TIMELINE_DEFAULT_FLUSH_INTERVAL_S: f64 = 5.0;
    pub const TIMELINE_DEFAULT_TDIGEST_DELTA: f64 = 100.0;
    pub const TIMELINE_DEFAULT_WINDOWS_S: [i64; 3] = [60, 300, 900];
    pub const RESOURCE_BUSY_UTIL_THRESHOLD: f64 = 1.2;
    pub const RESOURCE_BACKPRESSURE_RATIO_THRESHOLD: f64 = 0.50;
    pub const RESOURCE_REPORT_FRESHNESS_S: f64 = 5.0;
}
