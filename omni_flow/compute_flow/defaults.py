"""Centralized Compute Flow runtime hyperparameters, timeouts, limits, and
shared protocol/environment defaults.

Keep Python-side tuning knobs and shared protocol markers here instead of
scattering literals across entry, llm, diffusion, ops, and utils submodules.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Entry HTTP / Cache-Aware Routing defaults
# ---------------------------------------------------------------------------
DEFAULT_OUTER_HTTP_HOST: str = "127.0.0.1"
DEFAULT_OUTER_HTTP_PORT: int = 8181
DEFAULT_TTS_HTTP_HOST: str = "0.0.0.0"
DEFAULT_TTS_HTTP_PORT: int = 8182
DEFAULT_TTS_SAMPLE_RATE: int = 24000
DEFAULT_HTTP_CLIENT_MAX_SIZE_BYTES: int = 128 * 1024 * 1024
DEFAULT_SERVER_REGISTER_QUERY_INTERVAL_S: float = 0.1
DEFAULT_MAX_VIDEO_SESSIONS_UPPER_BOUND: int = 4

# Mirrors control_flow/src/hyperparams.rs::discovery::CACHE_* so Python and
# Rust CacheRoute policies stay aligned on a single specification.
CACHE_ROUTE_DEFAULT_PAGE_TOKENS: int = 128
CACHE_ROUTE_DEFAULT_TOP_K: int = 3
CACHE_ROUTE_DEFAULT_PROBE_TIMEOUT_MS: int = 25
CACHE_ROUTE_DEFAULT_SHORT_MAX_UNCACHED_TOKENS: int = 8192
CACHE_ROUTE_DEFAULT_WARM_HIT_RATIO_THRESHOLD: float = 0.70
CACHE_ROUTE_DEFAULT_REVISION: str = ""

# ---------------------------------------------------------------------------
# LLM / TTS / Forward-layout shared defaults
# ---------------------------------------------------------------------------
DEFAULT_CHECKPOINT_KV_RATIO_MULTIPLIER: int = 16
DEFAULT_SESSION_HOLD_IDLE_TIMEOUT_S: float = 10.0
DEFAULT_SESSION_HOLD_INITIAL_ALLOC_TIMEOUT_MS: float = 1000.0
DEFAULT_SESSION_HOLD_GROWTH_ALLOC_TIMEOUT_MS: float = 0.0
DEFAULT_MAX_POSITION_EMBEDDINGS: int = 128 * 1024
DEFAULT_CLEANUP_TIMEOUT_S: float = 30.0

FORWARD_LAYOUT_FIELDS: tuple[str, ...] = (
    "forward_mode",
    "batch_size",
    "seq_lens",
    "extend_seq_lens",
    "extend_prefix_lens",
    "req_pool_indices",
    "capture_hidden_mode",
)

# Mirrors compute_flow/llm/native/src/hyperparams.rs::TTS_CONDITION_TOKEN_ID.
TTS_CONDITION_TOKEN_ID: int = 2_000_000_001
SAMPLING_SEED_MASK: int = 0x7FFFFFFF

# ---------------------------------------------------------------------------
# Diffusion runtime scheduling windows
# ---------------------------------------------------------------------------
DIFFUSION_CROSS_REQUEST_BATCH_WAIT_NS: int = 100_000_000
DIFFUSION_INITIAL_CROSS_REQUEST_BATCH_WAIT_NS: int = 1_000_000_000
DIFFUSION_INGRESS_COOPERATIVE_WINDOW_S: float = 0.01
DIFFUSION_RENDEZVOUS_CLOSE_TIMEOUT_S: float = 10.0
DIFFUSION_RENDEZVOUS_CANCEL_POLL_INTERVAL_S: float = 0.05

# ---------------------------------------------------------------------------
# KV pool barrier & shared launch/compute env keys
# ---------------------------------------------------------------------------
ENV_KV_BARRIERS: str = "OMNI_FLOW_KV_BARRIERS"
ENV_KV_CAPACITY_GROUPS: str = "OMNI_FLOW_KV_CAPACITY_GROUPS"
ENV_KV_SYNC_EXPECTED_AUTO: str = "OMNI_FLOW_KV_SYNC_EXPECTED_AUTO"
ENV_REDIS_HOST: str = "__OMNI_FLOW_REDIS_HOST__"
ENV_REDIS_PORT: str = "__OMNI_FLOW_REDIS_PORT__"
ENV_REDIS_DB: str = "__OMNI_FLOW_REDIS_DB__"
ENV_REDIS_PASSWORD: str = "__OMNI_FLOW_REDIS_PASSWORD__"
KV_BARRIER_DEFAULT_TIMEOUT_S: float = 600.0
KV_BARRIER_DEFAULT_POLL_INTERVAL_S: float = 1.0
KV_BARRIER_ABORT_KEY_TTL_S: int = 3600
KV_BARRIER_MAX_CONSECUTIVE_REDIS_ERRORS: int = 10

# ---------------------------------------------------------------------------
# Modeling & Ops kernel chunk/cache heuristics
# ---------------------------------------------------------------------------
MOT_SLICE_PARTITION_CACHE_MAX: int = 64
MOT_GEN_HEAVY_MAX_ORDINARY_ROWS: int = 32
MOT_GEN_HEAVY_MIN_GENERATION_RATIO: int = 64
MOT_GEN_HEAVY_MIN_CUBLAS_GENERATION_ROWS: int = 2048
NPU_GDN_CHUNK_SIZE: int = 64
NPU_QSA_SPARSE_ATTN_ROW_CHUNK: int = 64
SNAKE_BETA_VECTOR_BYTES: int = 16
SNAKE_BETA_VECTORS_PER_PROGRAM: int = 256
DEFAULT_FA3_PREFIX_KV_CACHE_MAX_MB: int = 2048
