//! Centralized Compute Flow LLM & SGLang native runtime hyperparameters,
//! scheduling/batching waits, H2D staging bounds, sampling limits, and shared
//! forward-layout protocol fields.

/// Canonical forward-layout fields shared across LLM control and external
/// forward endpoints.
pub const FORWARD_LAYOUT_FIELDS: &[&str] = &[
    "forward_mode",
    "batch_size",
    "seq_lens",
    "extend_seq_lens",
    "extend_prefix_lens",
    "req_pool_indices",
    "capture_hidden_mode",
];

/// Fixed column offsets for native scheduler batch output metadata.
pub const NATIVE_OUTPUT_METADATA_COLUMN: usize = 51;
pub const NATIVE_CUSTOMIZED_METADATA_COLUMN: usize = 52;

/// Maximum accepted sampling-history tokens tracked per held execution.
pub const MAX_SAMPLING_HISTORY_TOKENS: usize = 1_048_576;

/// SGLang sampling numerical sentinel and metadata bounds.
pub const SAMPLING_EPS: f64 = 1e-6;
pub const TOP_K_ALL: i64 = 1 << 30;
pub const MAX_REQUEST_REASONING_END_TOKEN_IDS: usize = 32;

/// SGLang native scheduler intake and prefill batching wait defaults/caps.
pub const DEFAULT_INTAKE_READY_WAIT_MS: u64 = 6;
pub const MAX_INTAKE_READY_WAIT_MS: u64 = 100;
pub const DEFAULT_PREFILL_BATCH_MAX_WAIT_MS: u64 = 0;
pub const MAX_PREFILL_BATCH_MAX_WAIT_MS: u64 = 200;
pub const DEFAULT_PREFILL_BATCH_MIN_TOKENS: usize = 2048;

/// Pinned host-to-device staging ring bounds for request batch inputs.
pub const PINNED_H2D_RING_SIZE: usize = 4;
pub const PINNED_H2D_MIN_ALLOC_BYTES: usize = 4 * 1024 * 1024;
pub const PINNED_H2D_DEFAULT_MIN_BYTES: usize = 4096;
pub const PINNED_H2D_DEFAULT_MAX_BYTES: usize = 128 * 1024 * 1024;

/// Fixed-size collective output agreement wire frame bounds.
pub const OUTPUT_AGREEMENT_FRAME_BYTES: usize = 16 * 1024;
pub const OUTPUT_AGREEMENT_HEADER_BYTES: usize = 8;

/// Maximum wait for an already-reaping victim during capacity eviction.
pub const SESSION_EVICT_REAPING_WAIT_TIMEOUT_S: u64 = 5;
/// Maximum eviction-backed retry attempts under session capacity pressure.
pub const SESSION_CAPACITY_EVICT_MAX_RETRIES: usize = 4;
