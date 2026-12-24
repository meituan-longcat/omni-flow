"""Centralized Deploy Launch runtime hyperparameters, timeouts, poll intervals,
lease TTLs, log-relay bounds, and internal environment/Redis key prefixes.

Keep deployment tuning constants here so `config.py`, `launch.py`, `worker.py`,
`node_agent.py`, `cluster_reconciler.py`, `resource_conversion.py`, `daemon.py`,
`log_relay.py`, `process_fence.py`, `mm_runner.py`, `role_runner.py`, and
`cli.py` share one authoritative source without drift.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Ray / startup / shutdown / health supervision timeouts
# ---------------------------------------------------------------------------
# Ray derives its plasma store from host RAM. On shared machines that can be
# much larger than /dev/shm and compete with OmniFlow's MemoryManager pools.
DEFAULT_LOCAL_RAY_OBJECT_STORE_MEMORY_BYTES: int = 2 * 1024**3

DEFAULT_RAY_WAIT_TIMEOUT_S: int = 600
DEFAULT_MM_ACTOR_START_TIMEOUT_S: int = 180
DEFAULT_MM_INFO_TIMEOUT_S: int = 130
DEFAULT_MM_INFO_POLL_TIMEOUT_S: float = 120.0
DEFAULT_WORKER_READY_TIMEOUT_S: int = 300
DEFAULT_RESTART_TERMINATION_TIMEOUT_S: int = 60
DEFAULT_PROCESS_DRAIN_TIMEOUT_S: float = 60.0
DEFAULT_PROCESS_STOP_TIMEOUT_S: float = 30.0
DEFAULT_PROCESS_STOP_MAX_WORKERS: int = 16

DEFAULT_HEALTH_CHECK_INTERVAL_S: float = 10.0
DEFAULT_HEALTH_PROBE_TIMEOUT_S: float = 5.0
DEFAULT_HEALTH_FAILURE_THRESHOLD: int = 2
DEFAULT_HEALTH_FAILURE_WINDOW_S: float = 10.0

# ---------------------------------------------------------------------------
# Daemon & log relay bounds
# ---------------------------------------------------------------------------
DAEMON_STARTUP_TIMEOUT_S: int = 3
DAEMON_GRACEFUL_SHUTDOWN_TIMEOUT_S: int = 90

LINUX_F_SETPIPE_SZ: int = 1031
LOG_RELAY_PIPE_BYTES: int = 1024 * 1024
LOG_RELAY_BATCH_BYTES: int = 32 * 1024
LOG_RELAY_FLUSH_INTERVAL_S: float = 0.05
LOG_RELAY_READ_CHUNK_BYTES: int = 64 * 1024

# ---------------------------------------------------------------------------
# NodeAgent / ClusterReconciler / ResourceConversion defaults
# ---------------------------------------------------------------------------
DEFAULT_REDIS_HOST: str = "127.0.0.1"
DEFAULT_REDIS_PORT: int = 6379
DEFAULT_REDIS_DB: int = 0
DEFAULT_REDIS_SENTINEL_PORT: int = 26379
DEFAULT_REDIS_PUBLISH_MAX_ATTEMPTS: int = 5
DEFAULT_REDIS_ABORT_SOCKET_TIMEOUT_S: float = 3.0

DEFAULT_ZMQ_PROBE_TIMEOUT_S: float = 2.0
DEFAULT_STATUS_ENDPOINT_PROBE_TIMEOUT_S: float = 3.0

DEFAULT_NODE_AGENT_HEARTBEAT_TTL_S: int = 15
DEFAULT_NODE_AGENT_LEASE_TTL_MS: int = 10_000
DEFAULT_NODE_AGENT_POLL_INTERVAL_S: float = 0.5
DEFAULT_NODE_AGENT_MAX_RESTARTS: int = 5
DEFAULT_NODE_AGENT_STOP_TIMEOUT_S: float = 15.0
DEFAULT_NODE_AGENT_GRACEFUL_DRAIN_TIMEOUT_S: float = 25.0
DEFAULT_NODE_AGENT_ALLOCATION_DRAIN_TIMEOUT_S: float = 30.0
DEFAULT_NODE_AGENT_HEALTH_HOST: str = "0.0.0.0"
DEFAULT_NODE_AGENT_HEALTH_PORT: int = 18080

DEFAULT_SCHEDULER_LEASE_TTL_MS: int = 30_000
DEFAULT_RECONCILER_POLL_INTERVAL_S: float = 2.0
DEFAULT_RECONCILER_STOP_TIMEOUT_S: float = 30.0
DEFAULT_RECONCILER_THREAD_JOIN_TIMEOUT_S: float = 15.0
DEFAULT_CLUSTER_NODE_EVICT_GRACE_S: int = 30
DEFAULT_CLUSTER_RECONCILE_COOLDOWN_S: float = 5.0
DEFAULT_REMOTE_START_COMMAND_TIMEOUT_S: float = 30.0

DEFAULT_CONVERSION_POLL_INTERVAL_S: float = 0.25
DEFAULT_CONVERSION_RECEIPT_TIMEOUT_S: float = 60.0
DEFAULT_CONVERSION_DRAIN_ACK_TIMEOUT_S: float = 60.0
DEFAULT_CONVERSION_QUIET_TIMEOUT_S: float = 600.0
DEFAULT_CONVERSION_READY_TIMEOUT_S: float = 300.0
DEFAULT_CONVERSION_STOP_TIMEOUT_S: float = 10.0

# ---------------------------------------------------------------------------
# Shared deployment environment variable names & Redis prefixes
# ---------------------------------------------------------------------------
ENV_DEPLOY_PROCESS_OWNER: str = "OMNI_FLOW_DEPLOY_PROCESS_OWNER"
ENV_LAUNCH_KWARGS_FILE: str = "OMNI_FLOW_LAUNCH_KWARGS_FILE"
ENV_DAEMON_LOG_FILE: str = "OMNI_FLOW_DAEMON_LOG_FILE"
ENV_MM_SPEC_B64: str = "OMNI_FLOW_MM_SPEC_B64"
ENV_ROLE_SPEC_B64: str = "OMNI_FLOW_ROLE_SPEC_B64"
ENV_ROLE_READY_FILE: str = "OMNI_FLOW_ROLE_READY_FILE"
ENV_ROLE_READY_REDIS_KEY: str = "OMNI_FLOW_ROLE_READY_REDIS_KEY"
ENV_HEALTH_ENDPOINT_FILE: str = "OMNI_FLOW_HEALTH_ENDPOINT_FILE"
ENV_SERVICE_VERSION: str = "OMNI_FLOW_SERVICE_VERSION"
ENV_CLUSTER_ID: str = "OMNI_FLOW_CLUSTER_ID"
ENV_MODEL_VERSION: str = "OMNI_FLOW_MODEL_VERSION"
ENV_CACHE_FINGERPRINT: str = "OMNI_FLOW_CACHE_FINGERPRINT"

MM_INFO_REDIS_PREFIX: str = "omni:launch:mm_info:"
ROLE_READY_REDIS_PREFIX: str = "omni:launch:role_ready:"
