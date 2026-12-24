#!/usr/bin/env bash
# Safe two-host DeepSeek-V2 PD benchmark orchestrator.
#
# Every mutable object carries RUN_TAG. Cleanup validates that marker before it
# signals a recorded PID and removes only the two run-owned Ray resource groups.
set -euo pipefail

# CI follows start only after its full topology and stability checks. Verify
# that the same service is still live without bootstrapping the Ray SDK again.
if [[ "${1:-}" == ready ]]; then
  [[ $# == 3 ]] || exit 2
  expected_topology="$2"
  expected_run="$3"
  state="${OMNI_FLOW_PD_RUN_ROOT:-$(command -p dirname -- "${BASH_SOURCE[0]}")/runs}/active.env"
  [[ -r "${state}" ]] || exit 1
  # shellcheck disable=SC1090
  source "${state}"
  [[ "${RUN_ID:-}" == "${expected_run}" && "${TOPOLOGY:-}" == "${expected_topology}" && "${RUN_STATUS:-}" == running ]] || exit 1
  [[ -n "${RUN_TAG:-}" && "${SERVICE_PID:-}" =~ ^[1-9][0-9]*$ && -n "${ENTRY_HOST:-}" && "${ENTRY_PORT:-}" =~ ^[1-9][0-9]*$ ]] || exit 1
  command -p grep -zFqx -- "OMNI_FLOW_PD_SERVICE_MARKER=${RUN_TAG}-service" "/proc/${SERVICE_PID}/environ" || exit 1
  http_status="$(command -p curl --disable -sS --noproxy '*' --max-time 3 -o /dev/null -w '%{http_code}' -- "http://${ENTRY_HOST}:${ENTRY_PORT}/health")" || exit 1
  [[ "${http_status}" == 200 ]] || exit 1
  printf 'run=%s status=%s topology=%s\n' "${RUN_ID}" "${RUN_STATUS}" "${TOPOLOGY}"
  exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

# Preserve the selected SSH policy wrapper when Python changes PATH.
PD_SSH_BINARY="$(type -P ssh)"
export OMNI_FLOW_PD_SSH_BINARY="${PD_SSH_BINARY}"

# CI/SSH shells are non-interactive and must not depend on a previously
# activated virtualenv.  Put the explicitly selected interpreter first before
# create_env.sh resolves and freezes PYTHON.
OMNI_FLOW_PD_PYTHON_BIN="${OMNI_FLOW_PD_PYTHON_BIN:-}"
OMNI_FLOW_PD_REMOTE_PYTHON_BIN="${OMNI_FLOW_PD_REMOTE_PYTHON_BIN:-${OMNI_FLOW_PD_PYTHON_BIN}}"
PREFILL_MC_GID_INDEX_OVERRIDE="${PREFILL_MC_GID_INDEX:-}"
DECODE_MC_GID_INDEX_OVERRIDE="${DECODE_MC_GID_INDEX:-}"
if [[ -n "${OMNI_FLOW_PD_PYTHON_BIN}" ]]; then
  [[ -x "${OMNI_FLOW_PD_PYTHON_BIN}" ]] || {
    echo "OMNI_FLOW_PD_PYTHON_BIN is not executable: ${OMNI_FLOW_PD_PYTHON_BIN}" >&2
    exit 2
  }
  export PATH="$(dirname "${OMNI_FLOW_PD_PYTHON_BIN}"):${PATH}"
  # Keep the same interpreter when create_env.sh freezes the runtime entry.
  export OMNI_FLOW_PYTHON_BIN="${OMNI_FLOW_PYTHON_BIN:-${OMNI_FLOW_PD_PYTHON_BIN}}"
fi

# shellcheck disable=SC1091
source "${PROJECT_ROOT}/omni_flow/deploy/create_env.sh"

# Resolve the coordinator's Ray CLI auth once; SSH does not inherit its HOME/env.
ray_auth_exports="$("${PYTHON}" -m omni_flow.deploy.launch.ray_startup_env)"
eval "${ray_auth_exports}"
unset ray_auth_exports

OMNI_FLOW_PD_PYTHON_OVERLAY="${OMNI_FLOW_PD_PYTHON_OVERLAY:-${PROJECT_ROOT}}"
if [[ -d "${OMNI_FLOW_PD_PYTHON_OVERLAY}" ]]; then
  export PYTHONPATH="${OMNI_FLOW_PD_PYTHON_OVERLAY}${PYTHONPATH:+:${PYTHONPATH}}"
fi
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

# The runtime preflight runs inside freshly started Ray workers before role
# actor env is injected. Keep both daemons on the same IPC implementation.

# Ray deliberately sanitizes generic LD_PRELOAD during cluster connection.
# Keep the native C++ runtime needed by Mooncake in a dedicated, narrowly
# scoped variable; launch.py forwards only this file to each MM subprocess.
find_native_libstdcxx_preload() {
  local explicit="${OMNI_FLOW_MM_NATIVE_LIBSTDCXX_PRELOAD:-}"
  local candidate
  if [[ -n "${explicit}" ]]; then
    [[ -r "${explicit}" ]] || {
      echo "configured Mooncake libstdc++ preload is not readable: ${explicit}" >&2
      return 1
    }
    strings "${explicit}" | grep -Fx 'GLIBCXX_3.4.29' >/dev/null || {
      echo "configured Mooncake libstdc++ lacks GLIBCXX_3.4.29: ${explicit}" >&2
      return 1
    }
    printf '%s\n' "${explicit}"
    return 0
  fi
  for candidate in \
    /usr/local/cuda-*/nsight-compute-*/host/linux-desktop-glibc_2_11_3-x64/libstdc++.so.6 \
    /usr/local/cuda-*/nsight-systems-*/host-linux-x64/libstdc++.so.6; do
    [[ -r "${candidate}" ]] || continue
    if strings "${candidate}" | grep -Fx 'GLIBCXX_3.4.29' >/dev/null; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  echo "no readable libstdc++.so.6 providing GLIBCXX_3.4.29 was found for Mooncake" >&2
  return 1
}
OMNI_FLOW_MM_NATIVE_LIBSTDCXX_PRELOAD="$(find_native_libstdcxx_preload)" || exit 2
export OMNI_FLOW_MM_NATIVE_LIBSTDCXX_PRELOAD

ACTION="${1:-help}"
TOPOLOGY_ARG="${2:-${OMNI_FLOW_PD_TOPOLOGY:-p1d2}}"
RUN_ID_ARG="${3:-}"

REMOTE_SSH="${REMOTE_SSH:-hadoop-friday-llm@33.29.17.149}"
RAY_HEAD_IP="${RAY_HEAD_IP:-10.245.0.216}"
DECODE_NODE_IP="${DECODE_NODE_IP:-33.29.16.119}"
BASE_RAY_PORT="${RAY_PORT:-6380}"
BASE_REDIS_PORT="${REDIS_PORT:-17379}"
REDIS_PASSWORD="${OMNI_FLOW_PD_REDIS_PASSWORD:-}"
BASE_ENTRY_PORT="${ENTRY_PORT:-8181}"
RAY_PORT="${BASE_RAY_PORT}"
REDIS_PORT="${BASE_REDIS_PORT}"
ENTRY_PORT="${BASE_ENTRY_PORT}"
# Probe results, resolved on each host before preflight. Runtime MM actors
# independently use the same shared selector on their own host.
PREFILL_IB="auto"
DECODE_IB="auto"
OMNI_FLOW_MODEL_ROOT="${OMNI_FLOW_MODEL_ROOT:-/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/DeepSeek-V2-Lite}"
OMNI_FLOW_PD_RUN_ROOT="${OMNI_FLOW_PD_RUN_ROOT:-${SCRIPT_DIR}/runs}"
# The PD harness enables safe-only maintenance by default.  Production still
# defaults to disabled globally; this resource is strict-metadata on both
# sides, and the runtime skips any L1 victim that would remove the last
# complete remote provider.
OMNI_FLOW_WATERMARK_ENABLED="${OMNI_FLOW_WATERMARK_ENABLED:-true}"
OMNI_FLOW_WATERMARK_MAX_SLOTS_PER_TASK="${OMNI_FLOW_WATERMARK_MAX_SLOTS_PER_TASK:-8}"
OMNI_FLOW_PD_RAY_GPUS_PER_HOST="${OMNI_FLOW_PD_RAY_GPUS_PER_HOST:-2}"
OMNI_FLOW_PD_RAY_CPUS_PER_HOST="${OMNI_FLOW_PD_RAY_CPUS_PER_HOST:-16}"
OMNI_FLOW_PD_OBJECT_STORE_MEMORY_BYTES="${OMNI_FLOW_PD_OBJECT_STORE_MEMORY_BYTES:-2147483648}"
OMNI_FLOW_PD_START_TIMEOUT_S="${OMNI_FLOW_PD_START_TIMEOUT_S:-1800}"
# Ray workers on a cold shared filesystem can spend several minutes importing
# the backend before model loading begins.  Keep the launcher timeout separate
# from the outer service-readiness timeout and make it operator-configurable.
OMNI_FLOW_PD_LAUNCH_WAIT_TIMEOUT_S="${OMNI_FLOW_PD_LAUNCH_WAIT_TIMEOUT_S:-1200}"
OMNI_FLOW_PD_READY_PROBE_TIMEOUT_S="${OMNI_FLOW_PD_READY_PROBE_TIMEOUT_S:-2}"
OMNI_FLOW_PD_STABILITY_WINDOW_S="${OMNI_FLOW_PD_STABILITY_WINDOW_S:-90}"
OMNI_FLOW_PD_STABILITY_INTERVAL_S="${OMNI_FLOW_PD_STABILITY_INTERVAL_S:-10}"
OMNI_FLOW_PD_USE_EXISTING_RAY="${OMNI_FLOW_PD_USE_EXISTING_RAY:-1}"
PREFILL_MC_GID_INDEX="${PREFILL_MC_GID_INDEX_OVERRIDE}"
DECODE_MC_GID_INDEX="${DECODE_MC_GID_INDEX_OVERRIDE}"

BASE_RAY_CLIENT_PORT="${OMNI_FLOW_PD_RAY_CLIENT_PORT:-10031}"
BASE_NODE_MANAGER_PORT="${OMNI_FLOW_PD_NODE_MANAGER_PORT:-19001}"
BASE_OBJECT_MANAGER_PORT="${OMNI_FLOW_PD_OBJECT_MANAGER_PORT:-19002}"
BASE_DASHBOARD_AGENT_PORT="${OMNI_FLOW_PD_DASHBOARD_AGENT_PORT:-19003}"
BASE_DASHBOARD_AGENT_GRPC_PORT="${OMNI_FLOW_PD_DASHBOARD_AGENT_GRPC_PORT:-19004}"
BASE_RUNTIME_ENV_AGENT_PORT="${OMNI_FLOW_PD_RUNTIME_ENV_AGENT_PORT:-19005}"
BASE_METRICS_PORT="${OMNI_FLOW_PD_METRICS_PORT:-19006}"
BASE_MIN_WORKER_PORT="${OMNI_FLOW_PD_MIN_WORKER_PORT:-20000}"
BASE_MAX_WORKER_PORT="${OMNI_FLOW_PD_MAX_WORKER_PORT:-20199}"
TOPOLOGY_PORT_STRIDE="${OMNI_FLOW_PD_TOPOLOGY_PORT_STRIDE:-300}"
RAY_CLIENT_PORT="${BASE_RAY_CLIENT_PORT}"
NODE_MANAGER_PORT="${BASE_NODE_MANAGER_PORT}"
OBJECT_MANAGER_PORT="${BASE_OBJECT_MANAGER_PORT}"
DASHBOARD_AGENT_PORT="${BASE_DASHBOARD_AGENT_PORT}"
DASHBOARD_AGENT_GRPC_PORT="${BASE_DASHBOARD_AGENT_GRPC_PORT}"
RUNTIME_ENV_AGENT_PORT="${BASE_RUNTIME_ENV_AGENT_PORT}"
METRICS_PORT="${BASE_METRICS_PORT}"
MIN_WORKER_PORT="${BASE_MIN_WORKER_PORT}"
MAX_WORKER_PORT="${BASE_MAX_WORKER_PORT}"

GRAPH_CONFIG="${GRAPH_CONFIG:-${SCRIPT_DIR}/graph_pd_simple.py}"
DEFAULT_RESOURCE_CONFIG="${SCRIPT_DIR}/resource_pd.yaml"
RESOURCE_CONFIG="${RESOURCE_CONFIG:-${DEFAULT_RESOURCE_CONFIG}}"
APP_CONFIG="${APP_CONFIG:-${SCRIPT_DIR}/config_pd.yaml}"
OWNED_HELPER="${SCRIPT_DIR}/pd_owned_processes.py"
RAY_CLEANUP_HELPER="${SCRIPT_DIR}/pd_ray_owned_cleanup.py"
PD_CI_DIR="${PROJECT_ROOT}/omni_flow/ci/pd"
SERVICE_READINESS_HELPER="${PD_CI_DIR}/readiness.py"
LAYOUT_EVIDENCE_HELPER="${PD_CI_DIR}/layout_evidence.py"
IPC_PATH_GUARD="${SCRIPT_DIR}/pd_ipc_path_guard.py"
ACTIVE_STATE="${OMNI_FLOW_PD_RUN_ROOT}/active.env"

SSH=(
  "${PD_SSH_BINARY}" -o BatchMode=yes -o ConnectTimeout=10
)
if [[ -n "${OMNI_FLOW_PD_SSH_IDENTITY:-}" ]]; then
  SSH+=(-i "${OMNI_FLOW_PD_SSH_IDENTITY}")
fi
if [[ -n "${OMNI_FLOW_PD_SSH_KNOWN_HOSTS:-}" ]]; then
  SSH+=(
    -o StrictHostKeyChecking=yes
    -o "UserKnownHostsFile=${OMNI_FLOW_PD_SSH_KNOWN_HOSTS}"
  )
fi
# With no explicit CI identity policy, use the user's existing SSH config.

usage() {
  cat <<'EOF'
Usage:
  run_pd.sh preflight [p1d1|p1d2|p2d1|ptp1dtp2|ptp2dtp1|ptp2dtp2]
  run_pd.sh start     [p1d1|p1d2|p2d1|ptp1dtp2|ptp2dtp1|ptp2dtp2] [run-id]
  run_pd.sh benchmark [p1d1|p1d2|p2d1|ptp1dtp2|ptp2dtp1|ptp2dtp2] [ignored-run-id]
  run_pd.sh analyze
  run_pd.sh ready <topology> <run-id>
  run_pd.sh status
  run_pd.sh stop

PP/attention-DP/CP topologies also accept <source>_to_<target>, where each side is
single, tp2, dpa2, pp2, or cp2; at least one side is dpa2, pp2, or cp2.
CP on prefill uses attention CP; CP on decode uses decode context parallelism.
These presets declare a test matrix, not GPU/KV qualification. Example:
  run_pd.sh start pp2_to_dpa2 <run-id>
This allocates two GPUs per host: prefill PP2/TP1 and decode TP2/attention-DP2.
Attention DP partitions TP; it is not an extra independent replica multiplier.

The ready/benchmark/analyze/status/stop actions use runs/active.env. Only one active
run is managed at a time. A stale state file must be inspected and stopped
explicitly; start never adopts or removes unrelated processes.
EOF
}

sanitize() {
  local value="$1"
  value="${value//[^a-zA-Z0-9_-]/_}"
  [[ -n "${value}" ]] || return 1
  printf '%s' "${value}"
}

validate_derived_ipc_paths() {
  local groups=(
    --group "${OMNI_FLOW_PD_DECODE_GROUP}"
    --group "${OMNI_FLOW_PD_PREFILL_GROUP}"
  )
  "${PYTHON}" "${IPC_PATH_GUARD}" "${groups[@]}"
}

set_topology() {
  local axes shared_hosts
  axes="$("${PYTHON}" -c '
import sys
from omni_flow.examples.deepseek_v2_llm_only.pd_preflight import topology
t = topology(sys.argv[1])
print(t.prefill_replicas, t.prefill_tp, t.prefill_pp, t.prefill_attention_dp,
      t.decode_replicas, t.decode_tp, t.decode_pp, t.decode_attention_dp,
      t.prefill_cp, t.decode_cp, t.prefill_nodes, t.decode_nodes, int(t.shared_hosts))
' "$1")" || return 2
  read -r OMNI_FLOW_PREFILL_REPLICAS OMNI_FLOW_PREFILL_TP \
    OMNI_FLOW_PREFILL_PP OMNI_FLOW_PREFILL_ATTN_DP \
    OMNI_FLOW_DECODE_REPLICAS OMNI_FLOW_DECODE_TP \
    OMNI_FLOW_DECODE_PP OMNI_FLOW_DECODE_ATTN_DP \
    OMNI_FLOW_PREFILL_CP OMNI_FLOW_DECODE_CP \
    OMNI_FLOW_PREFILL_NODES OMNI_FLOW_DECODE_NODES shared_hosts <<<"${axes}"

  OMNI_FLOW_PD_TMP_CPU_GB=4
  OMNI_FLOW_PREFILL_PLACEMENT=PACK
  OMNI_FLOW_DECODE_PLACEMENT=PACK
  OMNI_FLOW_PREFILL_NODE_SELECTOR=prefill
  OMNI_FLOW_DECODE_NODE_SELECTOR=decode
  if (( shared_hosts )); then
    OMNI_FLOW_PD_TMP_CPU_GB=2
    OMNI_FLOW_PREFILL_PLACEMENT=STRICT_SPREAD
    OMNI_FLOW_DECODE_PLACEMENT=STRICT_SPREAD
    OMNI_FLOW_PREFILL_NODE_SELECTOR='in(prefill,decode)'
    OMNI_FLOW_DECODE_NODE_SELECTOR='in(prefill,decode)'
  fi
  OMNI_FLOW_PREFILL_ENABLE_CP=false
  OMNI_FLOW_PREFILL_CP_STRATEGY=null
  OMNI_FLOW_PREFILL_ATTENTION_BACKEND="${OMNI_FLOW_PREFILL_ATTENTION_BACKEND_OVERRIDE:-triton}"
  OMNI_FLOW_DECODE_ATTENTION_BACKEND="${OMNI_FLOW_DECODE_ATTENTION_BACKEND_OVERRIDE:-triton}"
  OMNI_FLOW_PREFILL_ENGINE_MAX_REQUESTS=64
  # This validator counts MM configuration declarations, not physical MM
  # actors. P/D have two declarations even when each spans both hosts.
  OMNI_FLOW_PD_EXPECTED_STRICT_GROUPS=2
  if (( OMNI_FLOW_PREFILL_CP > 1 )); then
    OMNI_FLOW_PREFILL_ENABLE_CP=true
    OMNI_FLOW_PREFILL_CP_STRATEGY=zigzag
    # Official MLA prefill-CP qualification uses bundled FA3 and batch size one.
    OMNI_FLOW_PREFILL_ATTENTION_BACKEND=fa3
    OMNI_FLOW_PREFILL_ENGINE_MAX_REQUESTS=1
  fi
  if (( OMNI_FLOW_DECODE_CP > 1 )); then
    # MLA DCP consumes gathered queries and returns per-shard LSE to its
    # caller. The bundled FlashInfer MLA backend implements that contract;
    # Triton's DCP path currently implements the MHA communication contract.
    OMNI_FLOW_DECODE_ATTENTION_BACKEND=flashinfer
  fi
  # Under pure L1Block(P) per-page ownership (PageStripe), both Prefill and
  # Decode share the same logical storage page size P = 128 / OMNI_FLOW_DECODE_CP
  # (64 when DCP=2, 128 otherwise) so every KV page transfers zero-permute 1:1.
  if (( 128 % OMNI_FLOW_DECODE_CP != 0 )); then
    echo "canonical KV page must be divisible by decode context width" >&2
    return 2
  fi
  local pd_page_size=$((128 / OMNI_FLOW_DECODE_CP))
  OMNI_FLOW_PREFILL_PAGE_SIZE="${pd_page_size}"
  OMNI_FLOW_DECODE_PAGE_SIZE="${pd_page_size}"
  OMNI_FLOW_PREFILL_ACCELERATORS=$((OMNI_FLOW_PREFILL_TP * OMNI_FLOW_PREFILL_PP))
  OMNI_FLOW_DECODE_ACCELERATORS=$((OMNI_FLOW_DECODE_TP * OMNI_FLOW_DECODE_PP))
  if [[ "${OMNI_FLOW_PREFILL_PLACEMENT}" == PACK ]] && (( OMNI_FLOW_PREFILL_REPLICAS * OMNI_FLOW_PREFILL_NODES > 1 )); then
    OMNI_FLOW_PREFILL_PLACEMENT=SPREAD
  fi
  if [[ "${OMNI_FLOW_DECODE_PLACEMENT}" == PACK ]] && (( OMNI_FLOW_DECODE_REPLICAS * OMNI_FLOW_DECODE_NODES > 1 )); then
    OMNI_FLOW_DECODE_PLACEMENT=SPREAD
  fi
  export \
    OMNI_FLOW_PD_TMP_CPU_GB OMNI_FLOW_PREFILL_NODES OMNI_FLOW_DECODE_NODES \
    OMNI_FLOW_PREFILL_PLACEMENT OMNI_FLOW_DECODE_PLACEMENT \
    OMNI_FLOW_PREFILL_NODE_SELECTOR OMNI_FLOW_DECODE_NODE_SELECTOR \
    OMNI_FLOW_PREFILL_REPLICAS OMNI_FLOW_PREFILL_TP \
    OMNI_FLOW_DECODE_REPLICAS OMNI_FLOW_DECODE_TP \
    OMNI_FLOW_PREFILL_CP OMNI_FLOW_DECODE_CP \
    OMNI_FLOW_PREFILL_PAGE_SIZE OMNI_FLOW_DECODE_PAGE_SIZE \
    OMNI_FLOW_PREFILL_ENABLE_CP OMNI_FLOW_PREFILL_CP_STRATEGY \
    OMNI_FLOW_PREFILL_ATTENTION_BACKEND OMNI_FLOW_DECODE_ATTENTION_BACKEND OMNI_FLOW_PREFILL_ENGINE_MAX_REQUESTS \
    OMNI_FLOW_PREFILL_PP OMNI_FLOW_DECODE_PP \
    OMNI_FLOW_PREFILL_ATTN_DP OMNI_FLOW_DECODE_ATTN_DP \
    OMNI_FLOW_PREFILL_ACCELERATORS OMNI_FLOW_DECODE_ACCELERATORS \
    OMNI_FLOW_PD_EXPECTED_STRICT_GROUPS
}

set_topology_ports() {
  # Ray agents can leave a just-closed TCP endpoint in TIME_WAIT after an
  # owned cluster stops.  Rebinding the same fixed runtime-env-agent port can
  # then kill the next topology's raylet even though no process is listening.
  # Give each sequential topology its own model-local port block so switching
  # topology never waits for another topology's TCP teardown.
  local multiplier
  case "$1" in
    p1d1) multiplier=0 ;;
    p1d2) multiplier=1 ;;
    p2d1) multiplier=2 ;;
    ptp1dtp2) multiplier=3 ;;
    ptp2dtp1) multiplier=4 ;;
    ptp2dtp2) multiplier=5 ;;
    *_to_*|p2dpa2_x2)
      multiplier="$("${PYTHON}" -c '
import sys
from omni_flow.examples.deepseek_v2_llm_only.pd_preflight import SUPPORTED_TOPOLOGIES
print(SUPPORTED_TOPOLOGIES.index(sys.argv[1]))
' "$1")" || return 2
      ;;
    *) echo "unsupported topology for port allocation: $1" >&2; return 2 ;;
  esac
  local offset=$((multiplier * TOPOLOGY_PORT_STRIDE))
  RAY_PORT=$((BASE_RAY_PORT + offset))
  REDIS_PORT=$((BASE_REDIS_PORT + offset))
  # An explicitly provisioned resource service spans the whole topology matrix.
  # Its persisted membership and port outlive individual model deployments.
  if [[ -n "${OMNI_FLOW_PD_REDIS_SERVICE:-}" ]]; then
    REDIS_PORT="${OMNI_FLOW_PD_REDIS_PORT:?shared resource Redis requires its existing port}"
    export OMNI_FLOW_PD_ALLOW_EXISTING_REDIS=1
  fi
  ENTRY_PORT=$((BASE_ENTRY_PORT + offset))
  RAY_CLIENT_PORT=$((BASE_RAY_CLIENT_PORT + offset))
  NODE_MANAGER_PORT=$((BASE_NODE_MANAGER_PORT + offset))
  OBJECT_MANAGER_PORT=$((BASE_OBJECT_MANAGER_PORT + offset))
  DASHBOARD_AGENT_PORT=$((BASE_DASHBOARD_AGENT_PORT + offset))
  DASHBOARD_AGENT_GRPC_PORT=$((BASE_DASHBOARD_AGENT_GRPC_PORT + offset))
  RUNTIME_ENV_AGENT_PORT=$((BASE_RUNTIME_ENV_AGENT_PORT + offset))
  METRICS_PORT=$((BASE_METRICS_PORT + offset))
  MIN_WORKER_PORT=$((BASE_MIN_WORKER_PORT + offset))
  MAX_WORKER_PORT=$((BASE_MAX_WORKER_PORT + offset))
  (( MAX_WORKER_PORT <= 65535 )) || {
    echo "topology port block exceeds TCP port range" >&2
    return 2
  }
  export RAY_PORT REDIS_PORT ENTRY_PORT
  export RAY_CLIENT_PORT NODE_MANAGER_PORT OBJECT_MANAGER_PORT
  export DASHBOARD_AGENT_PORT DASHBOARD_AGENT_GRPC_PORT
  export RUNTIME_ENV_AGENT_PORT METRICS_PORT MIN_WORKER_PORT MAX_WORKER_PORT
}

write_state() {
  umask 077
  mkdir -p "${OMNI_FLOW_PD_RUN_ROOT}" "${RUN_DIR}"
  local tmp="${ACTIVE_STATE}.tmp.$$"
  : >"${tmp}"
  local key
  for key in \
    RUN_ID RUN_TAG RUN_DIR RUN_STATUS TOPOLOGY \
    RESOURCE_CONFIG APP_CONFIG GRAPH_CONFIG \
    OMNI_FLOW_PD_TMP_CPU_GB OMNI_FLOW_PREFILL_NODES OMNI_FLOW_DECODE_NODES \
    OMNI_FLOW_PREFILL_PLACEMENT OMNI_FLOW_DECODE_PLACEMENT \
    OMNI_FLOW_PREFILL_NODE_SELECTOR OMNI_FLOW_DECODE_NODE_SELECTOR \
    OMNI_FLOW_PREFILL_REPLICAS OMNI_FLOW_PREFILL_TP \
    OMNI_FLOW_DECODE_REPLICAS OMNI_FLOW_DECODE_TP \
    OMNI_FLOW_PREFILL_CP OMNI_FLOW_DECODE_CP \
    OMNI_FLOW_PREFILL_PAGE_SIZE OMNI_FLOW_DECODE_PAGE_SIZE \
    OMNI_FLOW_PREFILL_ENABLE_CP OMNI_FLOW_PREFILL_CP_STRATEGY \
    OMNI_FLOW_PREFILL_ATTENTION_BACKEND OMNI_FLOW_DECODE_ATTENTION_BACKEND OMNI_FLOW_PREFILL_ENGINE_MAX_REQUESTS \
    OMNI_FLOW_PREFILL_PP OMNI_FLOW_DECODE_PP \
    OMNI_FLOW_PREFILL_ATTN_DP OMNI_FLOW_DECODE_ATTN_DP \
    OMNI_FLOW_PREFILL_ACCELERATORS OMNI_FLOW_DECODE_ACCELERATORS \
    OMNI_FLOW_PD_EXPECTED_STRICT_GROUPS OMNI_FLOW_VERIFY_REMOTE_BYTES \
    OMNI_FLOW_PD_PREFILL_GROUP OMNI_FLOW_PD_DECODE_GROUP \
    OMNI_FLOW_GP_NAMESPACE REDIS_PASSWORD REDIS_PID REDIS_START_TICKS SERVICE_PID SERVICE_PGID \
    HEAD_RAY_MARKER DECODE_RAY_MARKER HEAD_RAY_PIDS DECODE_RAY_PIDS \
    HEAD_AGENT_MARKER DECODE_AGENT_MARKER HEAD_NODE_ID DECODE_NODE_ID HEAD_AGENT_PIDS DECODE_AGENT_PIDS \
    RAY_HEAD_IP DECODE_NODE_IP RAY_PORT REDIS_PORT ENTRY_HOST ENTRY_PORT \
    RAY_CLIENT_PORT NODE_MANAGER_PORT OBJECT_MANAGER_PORT \
    DASHBOARD_AGENT_PORT DASHBOARD_AGENT_GRPC_PORT \
    RUNTIME_ENV_AGENT_PORT METRICS_PORT MIN_WORKER_PORT MAX_WORKER_PORT \
    REMOTE_SSH \
    PREFILL_IB DECODE_IB OMNI_FLOW_MODEL_ROOT; do
    printf '%s=%q\n' "${key}" "${!key:-}" >>"${tmp}"
  done
  mv "${tmp}" "${ACTIVE_STATE}"
  cp "${ACTIVE_STATE}" "${RUN_DIR}/state.env"
}

load_state() {
  if [[ ! -r "${ACTIVE_STATE}" ]]; then
    echo "no active run state: ${ACTIVE_STATE}" >&2
    return 1
  fi
  # The state is created by write_state with mode 0600 and shell-escaped
  # scalar values. Do not source a caller-provided path.
  # shellcheck disable=SC1090
  source "${ACTIVE_STATE}"
}

record_pids() {
  "${PYTHON}" "${OWNED_HELPER}" list --marker "$1" --pids-only
}

record_remote_pids() {
  timeout --signal=TERM --kill-after=2s 15s \
    "${SSH[@]}" "${REMOTE_SSH}" \
    python3 "${OWNED_HELPER}" list --marker "$1" --pids-only
}

merge_pid_lists() {
  "${PYTHON}" - "$@" <<'PY'
import sys
values = set()
for raw in sys.argv[1:]:
    for value in raw.split(","):
        if value.strip():
            values.add(int(value))
print(",".join(str(value) for value in sorted(values)))
PY
}

wait_ray_ports_released() {
  local host="$1"
  local timeout_s="${2:-30}"
  # A failed connect does not prove a port can be rebound: Ray's runtime-env
  # agent binds without SO_REUSEADDR and can fail on TIME_WAIT after shutdown.
  # Check on the owning host. This is a readiness check, not a port reservation.
  local -a probe_command=("${PYTHON}")
  if [[ "${host}" != "${RAY_HEAD_IP}" ]]; then
    probe_command=("${SSH[@]}" "${REMOTE_SSH}" python3)
  fi
  "${probe_command[@]}" - "${host}" "${timeout_s}" \
    "${RAY_PORT}" "${RAY_CLIENT_PORT}" "${NODE_MANAGER_PORT}" \
    "${OBJECT_MANAGER_PORT}" "${DASHBOARD_AGENT_PORT}" \
    "${DASHBOARD_AGENT_GRPC_PORT}" "${RUNTIME_ENV_AGENT_PORT}" \
    "${METRICS_PORT}" <<'PY'
import errno
import socket
import sys
import time

host = sys.argv[1]
deadline = time.monotonic() + float(sys.argv[2])
ports = [int(value) for value in sys.argv[3:]]
while True:
    unavailable = []
    for port in ports:
        with socket.socket() as sock:
            try:
                sock.bind((host, port))
            except OSError as error:
                if error.errno != errno.EADDRINUSE:
                    raise
                unavailable.append(port)
    if not unavailable:
        raise SystemExit(0)
    if time.monotonic() >= deadline:
        print(
            f"Ray ports not yet bindable on {host}: {unavailable}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    time.sleep(0.25)
PY
}

start_owned_redis() {
  if [[ -n "${OMNI_FLOW_PD_REDIS_SERVICE:-}" ]]; then
    # Resource membership/lifecycle is owned by the shared Redis manager.
    # Require both assigned nodes to be synchronized before model launch.
    export REDIS_PASSWORD RAY_HEAD_IP DECODE_NODE_IP REDIS_PORT
    "${PYTHON:-python3}" - <<'PY'
import os
from omni_flow.utils.redis_management.deployment import connection_config, wait_for_members
e = os.environ
hosts = [e["RAY_HEAD_IP"], e["DECODE_NODE_IP"]]
password = e["REDIS_PASSWORD"]
port = int(e["REDIS_PORT"])
sentinel_port = int(e["OMNI_FLOW_PD_REDIS_SENTINEL_PORT"])
wait_for_members(
    [connection_config(host, sentinel_port, 0, password) for host in hosts],
    e["OMNI_FLOW_PD_REDIS_SERVICE"], password,
    [(host, port) for host in hosts],
)
PY
    return $?
  fi
  local marker="${RUN_TAG}-redis"
  local log_path="${RUN_DIR}/logs/redis.log"
  setsid env OMNI_FLOW_PD_REDIS_MARKER="${marker}" \
    "${PYTHON:-python3}" -m omni_flow.utils.redis_management server \
      --bind 127.0.0.1 "${RAY_HEAD_IP}" \
      --port "${REDIS_PORT}" \
      --protected-mode yes \
      --requirepass "${REDIS_PASSWORD}" \
      --pidfile "${RUN_DIR}/redis.pid" \
      --save "" \
      --appendonly no \
    >"${log_path}" 2>&1 </dev/null &
  REDIS_PID=$!
  REDIS_START_TICKS="$(awk '{print $22}' "/proc/${REDIS_PID}/stat")"
  local deadline=$((SECONDS + 20))
  while (( SECONDS < deadline )); do
    if ! kill -0 "${REDIS_PID}" 2>/dev/null; then
      echo "run-owned Redis exited during startup; see ${log_path}" >&2
      return 1
    fi
    if REDISCLI_AUTH="${REDIS_PASSWORD}" \
        "${PYTHON:-python3}" -m omni_flow.utils.redis_management client -h "${RAY_HEAD_IP}" -p "${REDIS_PORT}" ping \
        2>/dev/null | grep -Fxq PONG; then
      REDISCLI_AUTH="${REDIS_PASSWORD}" \
        "${PYTHON:-python3}" -m omni_flow.utils.redis_management client -h "${RAY_HEAD_IP}" -p "${REDIS_PORT}" \
        set omni_flow_pd_owner "${RUN_TAG}" >/dev/null
    fi
    if [[ "$(REDISCLI_AUTH="${REDIS_PASSWORD}" \
          "${PYTHON:-python3}" -m omni_flow.utils.redis_management client -h "${RAY_HEAD_IP}" -p "${REDIS_PORT}" \
          get omni_flow_pd_owner 2>/dev/null)" == "${RUN_TAG}" ]] \
      && "${SSH[@]}" "${REMOTE_SSH}" \
        "timeout 2 bash -c 'exec 3<>/dev/tcp/${RAY_HEAD_IP}/${REDIS_PORT}'" \
        >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  echo "run-owned Redis is not reachable from both hosts" >&2
  return 1
}

stop_owned_redis() {
  [[ -n "${REDIS_PID:-}" ]] || return 0
  if ! kill -0 "${REDIS_PID}" 2>/dev/null; then
    return 0
  fi
  local pidfile="${RUN_DIR}/redis.pid"
  local current_start_ticks=""
  local command=""
  local owner=""
  current_start_ticks="$(awk '{print $22}' "/proc/${REDIS_PID}/stat" 2>/dev/null || true)"
  command="$(tr '\0' ' ' <"/proc/${REDIS_PID}/cmdline" 2>/dev/null || true)"
  owner="$(REDISCLI_AUTH="${REDIS_PASSWORD}" \
    "${PYTHON:-python3}" -m omni_flow.utils.redis_management client -h "${RAY_HEAD_IP}" -p "${REDIS_PORT}" \
    get omni_flow_pd_owner 2>/dev/null || true)"
  if [[ ! -r "${pidfile}" ]] \
      || [[ "$(tr -d '[:space:]' <"${pidfile}")" != "${REDIS_PID}" ]] \
      || [[ -z "${REDIS_START_TICKS:-}" ]] \
      || [[ "${current_start_ticks}" != "${REDIS_START_TICKS}" ]] \
      || [[ "${command}" != redis-server*":${REDIS_PORT}"* ]] \
      || [[ "${owner}" != "${RUN_TAG}" ]]; then
    echo "refusing to stop Redis without exact run ownership" >&2
    return 1
  fi
  kill -TERM "${REDIS_PID}" 2>/dev/null || true
  local deadline=$((SECONDS + 10))
  while kill -0 "${REDIS_PID}" 2>/dev/null && (( SECONDS < deadline )); do
    sleep 1
  done
  if kill -0 "${REDIS_PID}" 2>/dev/null; then
    current_start_ticks="$(awk '{print $22}' "/proc/${REDIS_PID}/stat" 2>/dev/null || true)"
    owner="$(REDISCLI_AUTH="${REDIS_PASSWORD}" \
      "${PYTHON:-python3}" -m omni_flow.utils.redis_management client -h "${RAY_HEAD_IP}" -p "${REDIS_PORT}" \
      get omni_flow_pd_owner 2>/dev/null || true)"
    if [[ "${current_start_ticks}" == "${REDIS_START_TICKS}" ]] \
        && [[ "${owner}" == "${RUN_TAG}" ]]; then
      kill -KILL "${REDIS_PID}" 2>/dev/null || true
    fi
  fi
  wait "${REDIS_PID}" 2>/dev/null || true
  ! kill -0 "${REDIS_PID}" 2>/dev/null
}

detect_model_dimensions() {
  if [[ -n "${OMNI_FLOW_MODEL_HIDDEN_SIZE:-}" && \
        -n "${OMNI_FLOW_QWEN3_VL_DEEPSTACK_SIZE:-}" ]]; then
    export OMNI_FLOW_MODEL_HIDDEN_SIZE OMNI_FLOW_QWEN3_VL_DEEPSTACK_SIZE
    return
  fi
  read -r detected_hidden detected_deepstack < <(
    "${PYTHON}" -c \
      'from transformers import AutoConfig; import os; from omni_flow.examples.qwen3_vl.role_impl.config import decoder_hidden_and_deepstack_size; c=AutoConfig.from_pretrained(os.environ["OMNI_FLOW_MODEL_ROOT"], trust_remote_code=True); print(*decoder_hidden_and_deepstack_size(c))'
  )
  export OMNI_FLOW_MODEL_HIDDEN_SIZE="${OMNI_FLOW_MODEL_HIDDEN_SIZE:-${detected_hidden}}"
  export OMNI_FLOW_QWEN3_VL_DEEPSTACK_SIZE="${OMNI_FLOW_QWEN3_VL_DEEPSTACK_SIZE:-${detected_deepstack}}"
}

run_preflight() {
  set_topology "${TOPOLOGY_ARG}"
  set_topology_ports "${TOPOLOGY_ARG}"
  PREFILL_IB="$("${PYTHON}" "${SCRIPT_DIR}/ib_device.py" \
    --hostname "${RAY_HEAD_IP}")" || return 1
  local selector_command
  printf -v selector_command '%q - --hostname %q' \
    "${OMNI_FLOW_PD_REMOTE_PYTHON_BIN:-python3}" "${DECODE_NODE_IP}"
  if [[ -n "${OMNI_FLOW_IB_DEVICE:-}" ]]; then
    local selector_override
    printf -v selector_override ' --device %q' "${OMNI_FLOW_IB_DEVICE}"
    selector_command+="${selector_override}"
  fi
  DECODE_IB="$("${SSH[@]}" "${REMOTE_SSH}" \
    "${selector_command}" \
    < "${SCRIPT_DIR}/ib_device.py")" || return 1
  if [[ -z "${PREFILL_MC_GID_INDEX}" ]]; then
    PREFILL_MC_GID_INDEX="$("${PYTHON}" \
      "${SCRIPT_DIR}/ib_device.py" --device "${PREFILL_IB}" \
      --gid-index --hostname "${RAY_HEAD_IP}")" || return 1
  fi
  if [[ -z "${DECODE_MC_GID_INDEX}" ]]; then
    printf -v selector_command '%q - --device %q --gid-index --hostname %q' \
      "${OMNI_FLOW_PD_REMOTE_PYTHON_BIN:-python3}" "${DECODE_IB}" \
      "${DECODE_NODE_IP}"
    DECODE_MC_GID_INDEX="$("${SSH[@]}" "${REMOTE_SSH}" \
      "${selector_command}" \
      < "${SCRIPT_DIR}/ib_device.py")" || return 1
  fi
  export REMOTE_SSH RAY_HEAD_IP RAY_PORT REDIS_PORT ENTRY_PORT
  export PREFILL_IB DECODE_IB OMNI_FLOW_MODEL_ROOT
  export OMNI_FLOW_PD_PYTHON_OVERLAY
  local existing_args=()
  [[ "${OMNI_FLOW_PD_USE_EXISTING_RAY}" == "1" ]] && existing_args+=(--allow-existing-ray)
  [[ "${OMNI_FLOW_PD_ALLOW_EXISTING_REDIS:-0}" == "1" ]] \
    && existing_args+=(--allow-existing-redis)
  "${PYTHON}" "${SCRIPT_DIR}/pd_preflight.py" \
    --topology "${TOPOLOGY_ARG}" \
    --model-root "${OMNI_FLOW_MODEL_ROOT}" \
    --resource "${RESOURCE_CONFIG}" \
    --app-config "${APP_CONFIG}" \
    --python-overlay "${OMNI_FLOW_PD_PYTHON_OVERLAY}" \
    --remote-python "${OMNI_FLOW_PD_REMOTE_PYTHON_BIN:-python3}" \
    --prefill-mc-gid-index "${PREFILL_MC_GID_INDEX}" \
    --decode-mc-gid-index "${DECODE_MC_GID_INDEX}" \
    "${existing_args[@]}" \
    --output "${PREFLIGHT_OUTPUT:-/dev/null}"
}

run_owned_cluster_runtime_preflight() {
  # The first preflight runs before a harness-owned Ray cluster exists, so it
  # can only validate static host/config prerequisites.  Once both labelled
  # nodes have joined, repeat the probe in existing-cluster mode: this is the
  # point where the production-shaped 4 GiB/64 MiB Mooncake MR gate can run on
  # the actual prefill/decode nodes, before either Memory Manager is launched.
  local saved_use_existing_ray="${OMNI_FLOW_PD_USE_EXISTING_RAY}"
  local runtime_rc=0
  local artifact_rc=1
  local runtime_output="/tmp/${RUN_TAG}_preflight.runtime.json"
  OMNI_FLOW_PD_USE_EXISTING_RAY=1
  OMNI_FLOW_PD_ALLOW_EXISTING_REDIS=1 PREFLIGHT_OUTPUT="${runtime_output}" \
    run_preflight || runtime_rc=$?
  OMNI_FLOW_PD_USE_EXISTING_RAY="${saved_use_existing_ray}"
  # Persist the large-probe result locally first. A transient shared-filesystem
  # error must not make a successful MR gate look like a failed probe.
  if [[ -f "${runtime_output}" ]]; then
    for _ in 1 2 3; do
      if cp -- "${runtime_output}" "${RUN_DIR}/preflight.runtime.json"; then
        artifact_rc=0
        break
      fi
      sleep 1
    done
  fi
  if (( runtime_rc == 0 && artifact_rc != 0 )); then
    echo "runtime preflight passed but its artifact could not be persisted" >&2
    runtime_rc="${artifact_rc}"
  fi
  return "${runtime_rc}"
}

start_head_ray() {
  # Ray's daemon children otherwise retain the caller's process group. Some
  # orchestration environments reap that group as soon as `run_pd.sh start`
  # returns. A detached session makes run ownership independent of the shell.
  local ray_system_config
  ray_system_config='{"agent_register_timeout_ms":120000}'
  if [[ -n "${OMNI_FLOW_PD_RAY_SYSTEM_CONFIG:-}" ]]; then
    ray_system_config="${OMNI_FLOW_PD_RAY_SYSTEM_CONFIG}"
  fi
  setsid env OMNI_FLOW_LOG_DIR="${RUN_DIR}/logs/roles/prefill" \
    OMNI_FLOW_PD_RAY_MARKER="${HEAD_RAY_MARKER}" \
    RAY_raylet_start_wait_time_s="${RAY_raylet_start_wait_time_s:-180}" \
    "${PYTHON}" -m ray.scripts.scripts start --head \
    --node-ip-address="${RAY_HEAD_IP}" \
    --port="${RAY_PORT}" \
    --ray-client-server-port="${RAY_CLIENT_PORT}" \
    --node-manager-port="${NODE_MANAGER_PORT}" \
    --object-manager-port="${OBJECT_MANAGER_PORT}" \
    --dashboard-agent-listen-port="${DASHBOARD_AGENT_PORT}" \
    --dashboard-agent-grpc-port="${DASHBOARD_AGENT_GRPC_PORT}" \
    --runtime-env-agent-port="${RUNTIME_ENV_AGENT_PORT}" \
    --metrics-export-port="${METRICS_PORT}" \
    --min-worker-port="${MIN_WORKER_PORT}" \
    --max-worker-port="${MAX_WORKER_PORT}" \
    --num-gpus="${OMNI_FLOW_PD_RAY_GPUS_PER_HOST}" \
    --num-cpus="${OMNI_FLOW_PD_RAY_CPUS_PER_HOST}" \
    --object-store-memory="${OMNI_FLOW_PD_OBJECT_STORE_MEMORY_BYTES}" \
    --labels="omni_flow.role=prefill" \
    --temp-dir="${HEAD_RAY_MARKER}" \
    --system-config="${ray_system_config}" \
    --include-dashboard=false \
    --disable-usage-stats \
    >"${RUN_DIR}/logs/ray_head_start.log" 2>&1
}

start_decode_ray() {
  # SSH joins command arguments into a remote shell command. Quote each one
  # explicitly so paths and inherited library values remain literal there.
  local remote_command
  printf -v remote_command '%q ' env -u BASH_ENV bash -s -- \
    "${PROJECT_ROOT}" "${RAY_HEAD_IP}" "${DECODE_NODE_IP}" "${RAY_PORT}" \
    "${RAY_CLIENT_PORT}" "${NODE_MANAGER_PORT}" "${OBJECT_MANAGER_PORT}" \
    "${DASHBOARD_AGENT_PORT}" "${DASHBOARD_AGENT_GRPC_PORT}" \
    "${RUNTIME_ENV_AGENT_PORT}" "${METRICS_PORT}" "${MIN_WORKER_PORT}" \
    "${MAX_WORKER_PORT}" "${OMNI_FLOW_PD_RAY_GPUS_PER_HOST}" \
    "${OMNI_FLOW_PD_RAY_CPUS_PER_HOST}" \
    "${OMNI_FLOW_PD_OBJECT_STORE_MEMORY_BYTES}" "${DECODE_RAY_MARKER}" \
    "${RUN_DIR}/logs/roles/decode" "${OMNI_FLOW_PD_PYTHON_OVERLAY}" \
    "${OMNI_FLOW_PD_REMOTE_PYTHON_BIN:-python3}" \
    "${OMNI_FLOW_DATA_FLOW_VERSION:-v2}" "${OMNI_FLOW_V2_DAEMON:-}" \
    "${OMNI_FLOW_V2_NATIVE_PYTHONPATH:-}" "${OMNI_FLOW_V2_TRANSFER_LIBRARY:-}" \
    "${LD_LIBRARY_PATH:-}" \
    "${CC:-}" "${CXX:-}" "${NVCC_CCBIN:-}" "${CUDA_HOME:-}" \
    "${CPATH:-}" "${TRITON_PTXAS_PATH:-}" \
    "${PYTHONPYCACHEPREFIX:-}" "${PYTHONDONTWRITEBYTECODE:-}" \
    "${RAY_AUTH_MODE:-}" "${RAY_AUTH_TOKEN_PATH:-}" \
    "${SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK:-}"
  "${SSH[@]}" "${REMOTE_SSH}" "${remote_command}" \
    >"${RUN_DIR}/logs/ray_decode_start.log" 2>&1 <<'REMOTE'
set -euo pipefail
project_root="$1"; head_ip="$2"; node_ip="$3"; ray_port="$4"
client_port="$5"; node_port="$6"; object_port="$7"; agent_port="$8"
agent_grpc="$9"; shift 9
runtime_port="$1"; metrics_port="$2"; worker_min="$3"; worker_max="$4"
num_gpus="$5"; num_cpus="$6"; object_store_memory="$7"; marker="$8"
log_dir="$9"; python_overlay="${10}"
python_bin="${11}"
# SSH does not inherit the orchestrator's environment. Pin the same explicit
# native artifacts before create_env.sh constructs the worker Python path.
export OMNI_FLOW_DATA_FLOW_VERSION="${12}" OMNI_FLOW_V2_DAEMON="${13}"
export OMNI_FLOW_V2_NATIVE_PYTHONPATH="${14}" OMNI_FLOW_V2_TRANSFER_LIBRARY="${15}"
export LD_LIBRARY_PATH="${16}"
# JIT kernels must use the same host compiler and CUDA headers on both nodes.
# In particular, CUDA C++20 code cannot fall back to an older system GCC.
shift 16
for toolchain_name in CC CXX NVCC_CCBIN CUDA_HOME CPATH TRITON_PTXAS_PATH \
    PYTHONPYCACHEPREFIX PYTHONDONTWRITEBYTECODE RAY_AUTH_MODE RAY_AUTH_TOKEN_PATH \
    SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK; do
  if [[ -n "$1" ]]; then
    export "${toolchain_name}=$1"
  else
    unset "${toolchain_name}"
  fi
  shift
done
# SSH does not inherit the selected environment's user-site isolation. Ray
# workers must resolve packages from the pinned interpreter on both nodes.
export PYTHONNOUSERSITE=1
unset RAY_AUTH_TOKEN
unset PYTHONHOME PYTHONEXECUTABLE __PYVENV_LAUNCHER__
if [[ "${python_bin}" != */* ]]; then
  python_bin="$(command -v -- "${python_bin}" || true)"
fi
[[ -x "${python_bin}" ]] || { echo "remote Python is not executable: ${python_bin}" >&2; exit 2; }
export PATH="$(dirname "${python_bin}"):${PATH}"
# Pin create_env.sh to the interpreter explicitly passed by the orchestrator.
# Relying on PATH alone permits a pre-existing remote OMNI_FLOW_PYTHON_BIN to
# silently select another Python, so preflight can pass while Ray startup uses
# an environment without the ray package.
export OMNI_FLOW_PYTHON_BIN="${python_bin}"
# shellcheck disable=SC1090
source "${project_root}/omni_flow/deploy/create_env.sh" >/dev/null
# Fail here if the assigned node cannot use the same file-backed auth.
"${PYTHON}" -m omni_flow.deploy.launch.ray_startup_env >/dev/null
if [[ -d "${python_overlay}" ]]; then
  export PYTHONPATH="${python_overlay}${PYTHONPATH:+:${PYTHONPATH}}"
fi
export PYTHONPATH="${project_root}:${PYTHONPATH}"
setsid env OMNI_FLOW_LOG_DIR="${log_dir}" \
  OMNI_FLOW_PD_RAY_MARKER="${marker}" \
  RAY_raylet_start_wait_time_s="${RAY_raylet_start_wait_time_s:-180}" \
  "${PYTHON}" -m ray.scripts.scripts start \
  --address="${head_ip}:${ray_port}" \
  --node-ip-address="${node_ip}" \
  --ray-client-server-port="${client_port}" \
  --node-manager-port="${node_port}" \
  --object-manager-port="${object_port}" \
  --dashboard-agent-listen-port="${agent_port}" \
  --dashboard-agent-grpc-port="${agent_grpc}" \
  --runtime-env-agent-port="${runtime_port}" \
  --metrics-export-port="${metrics_port}" \
  --min-worker-port="${worker_min}" \
  --max-worker-port="${worker_max}" \
  --num-gpus="${num_gpus}" --num-cpus="${num_cpus}" \
  --object-store-memory="${object_store_memory}" \
  --labels="omni_flow.role=decode" \
  --temp-dir="${marker}" \
  --disable-usage-stats
REMOTE
}

wait_cluster() {
  local deadline=$((SECONDS + 120))
  while (( SECONDS < deadline )); do
    if "${PYTHON}" - "${RAY_HEAD_IP}:${RAY_PORT}" <<'PY' >/dev/null 2>&1
import ray, sys
ray.init(address=sys.argv[1], ignore_reinit_error=True, logging_level="ERROR")
alive = [n for n in ray.nodes() if n.get("Alive")]
labels = [n.get("Labels", {}) for n in alive]
resources = ray.cluster_resources()
ok = (len(alive) == 2 and resources.get("GPU", 0) >= 4 and
      any(x.get("omni_flow.role") == "prefill" for x in labels) and
      any(x.get("omni_flow.role") == "decode" for x in labels))
ray.shutdown()
raise SystemExit(0 if ok else 1)
PY
    then
      return 0
    fi
    sleep 2
  done
  echo "Ray cluster did not reach the exact two-node labelled topology" >&2
  return 1
}

start_head_node_agent() {
  setsid env OMNI_FLOW_LOG_DIR="${RUN_DIR}/logs/roles/prefill" \
    OMNI_FLOW_PD_RAY_MARKER="${HEAD_AGENT_MARKER}" \
    "${PYTHON}" -m omni_flow.deploy.launch.cli node-agent \
    --redis-host "${RAY_HEAD_IP}" --redis-port "${REDIS_PORT}" \
    --redis-password "${REDIS_PASSWORD}" \
    --namespace "${RUN_TAG}" \
    --node-id "${HEAD_NODE_ID}" \
    --host-ip "${RAY_HEAD_IP}" \
    --health-port 0 \
    --label "omni_flow.role=prefill" \
    >"${RUN_DIR}/logs/roles/prefill/node_agent.log" 2>&1 </dev/null &
}

start_decode_node_agent() {
  local remote_command
  printf -v remote_command '%q ' env -u BASH_ENV bash -s -- \
    "${PROJECT_ROOT}" "${RAY_HEAD_IP}" "${REDIS_PORT}" "${DECODE_NODE_IP}" \
    "${RUN_TAG}" "${DECODE_NODE_ID}" "${DECODE_AGENT_MARKER}" \
    "${RUN_DIR}/logs/roles/decode" "${OMNI_FLOW_PD_PYTHON_OVERLAY}" \
    "${OMNI_FLOW_PD_REMOTE_PYTHON_BIN:-python3}" \
    "${OMNI_FLOW_DATA_FLOW_VERSION:-v2}" "${OMNI_FLOW_V2_DAEMON:-}" \
    "${OMNI_FLOW_V2_NATIVE_PYTHONPATH:-}" "${OMNI_FLOW_V2_TRANSFER_LIBRARY:-}" \
    "${OMNI_FLOW_NATIVE_LIBRARY:-}" "${OMNI_FLOW_DATA_FLOW_KERNEL_LIBRARY:-}" \
    "${OMNI_FLOW_TORCH_COLLECTIVE_LIBRARY:-}" "${LD_LIBRARY_PATH:-}" \
    "${CC:-}" "${CXX:-}" "${NVCC_CCBIN:-}" "${CUDA_HOME:-}" \
    "${CPATH:-}" "${TRITON_PTXAS_PATH:-}" \
    "${PYTHONPYCACHEPREFIX:-}" "${PYTHONDONTWRITEBYTECODE:-}" \
    "${SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK:-}" \
    "${REDIS_PASSWORD}"
  "${SSH[@]}" "${REMOTE_SSH}" "${remote_command}" \
    >"${RUN_DIR}/logs/node_agent_decode_start.log" 2>&1 <<'REMOTE_AGENT'
set -euo pipefail
project_root="$1"; redis_host="$2"; redis_port="$3"; node_ip="$4"
namespace="$5"; node_id="$6"; marker="$7"; log_dir="$8"
python_overlay="$9"; shift 9
python_bin="$1"
export OMNI_FLOW_DATA_FLOW_VERSION="$2" OMNI_FLOW_V2_DAEMON="$3"
export OMNI_FLOW_V2_NATIVE_PYTHONPATH="$4" OMNI_FLOW_V2_TRANSFER_LIBRARY="$5"
export OMNI_FLOW_NATIVE_LIBRARY="$6" OMNI_FLOW_DATA_FLOW_KERNEL_LIBRARY="$7"
export OMNI_FLOW_TORCH_COLLECTIVE_LIBRARY="$8" LD_LIBRARY_PATH="$9"
shift 9
for toolchain_name in CC CXX NVCC_CCBIN CUDA_HOME CPATH TRITON_PTXAS_PATH \
    PYTHONPYCACHEPREFIX PYTHONDONTWRITEBYTECODE \
    SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK; do
  if [[ -n "$1" ]]; then
    export "${toolchain_name}=$1"
  else
    unset "${toolchain_name}"
  fi
  shift
done
redis_password="$1"
export PYTHONNOUSERSITE=1
unset PYTHONHOME PYTHONEXECUTABLE __PYVENV_LAUNCHER__
if [[ "${python_bin}" != */* ]]; then
  python_bin="$(command -v -- "${python_bin}" || true)"
fi
[[ -x "${python_bin}" ]] || { echo "remote Python is not executable: ${python_bin}" >&2; exit 2; }
export PATH="$(dirname "${python_bin}"):${PATH}"
if [[ -n "${OMNI_FLOW_V2_DAEMON:-}" ]]; then
  export PATH="$(dirname "${OMNI_FLOW_V2_DAEMON}"):${PATH}"
fi
export OMNI_FLOW_PYTHON_BIN="${python_bin}"
# shellcheck disable=SC1090
source "${project_root}/omni_flow/deploy/create_env.sh" >/dev/null
if [[ -d "${python_overlay}" ]]; then
  export PYTHONPATH="${python_overlay}${PYTHONPATH:+:${PYTHONPATH}}"
fi
export PYTHONPATH="${project_root}:${PYTHONPATH}"
if [[ -n "${OMNI_FLOW_V2_NATIVE_PYTHONPATH:-}" ]]; then
  export PYTHONPATH="${OMNI_FLOW_V2_NATIVE_PYTHONPATH}:${PYTHONPATH}"
fi
mkdir -p "${log_dir}"
setsid env OMNI_FLOW_LOG_DIR="${log_dir}" \
  OMNI_FLOW_PD_RAY_MARKER="${marker}" \
  "${PYTHON}" -m omni_flow.deploy.launch.cli node-agent \
  --redis-host "${redis_host}" --redis-port "${redis_port}" \
  --redis-password "${redis_password}" \
  --namespace "${namespace}" \
  --node-id "${node_id}" \
  --host-ip "${node_ip}" \
  --health-port 0 \
  --label "omni_flow.role=decode" \
  >"${log_dir}/node_agent.log" 2>&1 </dev/null &
REMOTE_AGENT
}

wait_node_agents() {
  local deadline=$((SECONDS + 60))
  while (( SECONDS < deadline )); do
    if REDIS_PASSWORD="${REDIS_PASSWORD}" "${PYTHON}" - \
      "${RAY_HEAD_IP}" "${REDIS_PORT}" "${RUN_TAG}" "${HEAD_NODE_ID}" "${DECODE_NODE_ID}" <<'PY' >/dev/null 2>&1
import os, sys
from omni_flow.control_flow import native as cf_native
host, port, ns, head_id, decode_id = sys.argv[1:6]
pw = os.environ.get("REDIS_PASSWORD", "")
auth = f":{pw}@" if pw else ""
sched = cf_native().ClusterScheduler(f"redis://{auth}{host}:{int(port)}/0", ns)
nodes = {str(n.get("node_id")): n for n in sched.live_nodes()}
head = nodes.get(head_id)
dec = nodes.get(decode_id)
ok = (
    head is not None and (head.get("labels") or {}).get("omni_flow.role") == "prefill"
    and dec is not None and (dec.get("labels") or {}).get("omni_flow.role") == "decode"
    and len(head.get("accelerator_ids") or []) >= 2
    and len(dec.get("accelerator_ids") or []) >= 2
)
raise SystemExit(0 if ok else 1)
PY
    then
      return 0
    fi
    sleep 1
  done
  echo "NodeAgents did not register prefill+decode nodes in ClusterScheduler" >&2
  return 1
}

stop_node_agents() {
  local live_head_agent="" live_decode_agent=""
  if [[ -n "${HEAD_AGENT_MARKER:-}" ]]; then
    live_head_agent="$(record_pids "${HEAD_AGENT_MARKER}" 2>/dev/null || true)"
    HEAD_AGENT_PIDS="$(merge_pid_lists "${HEAD_AGENT_PIDS:-}" "${live_head_agent}")"
    if [[ -n "${HEAD_AGENT_PIDS:-}" ]]; then
      "${PYTHON}" "${OWNED_HELPER}" terminate \
        --marker "${HEAD_AGENT_MARKER}" --expected-pids "${HEAD_AGENT_PIDS}" \
        >"${RUN_DIR}/logs/node_agent_head_stop.json" 2>&1 || true
    fi
  fi
  if [[ -n "${DECODE_AGENT_MARKER:-}" ]]; then
    live_decode_agent="$(record_remote_pids "${DECODE_AGENT_MARKER}" 2>/dev/null || true)"
    DECODE_AGENT_PIDS="$(merge_pid_lists "${DECODE_AGENT_PIDS:-}" "${live_decode_agent}")"
    if [[ -n "${DECODE_AGENT_PIDS:-}" ]]; then
      timeout --signal=TERM --kill-after=2s 30s \
        "${SSH[@]}" "${REMOTE_SSH}" python3 "${OWNED_HELPER}" terminate \
        --marker "${DECODE_AGENT_MARKER}" --expected-pids "${DECODE_AGENT_PIDS}" \
        >"${RUN_DIR}/logs/node_agent_decode_stop.json" 2>&1 || true
    fi
  fi
}

run_service_stability_gate() {
  local window="${OMNI_FLOW_PD_STABILITY_WINDOW_S}"
  local interval="${OMNI_FLOW_PD_STABILITY_INTERVAL_S}"
  local started="${SECONDS}"
  local probes=0
  local output="${RUN_DIR}/service_stability.json"
  local log="${RUN_DIR}/service_stability.log"
  : >"${log}"
  while (( SECONDS - started < window )); do
    sleep "${interval}"
    probes=$((probes + 1))
    if ! kill -0 "${SERVICE_PID}" 2>/dev/null; then
      echo "service died during stability window" >&2
      return 1
    fi
    if ! "${PYTHON}" "${SERVICE_READINESS_HELPER}" \
      --cluster-namespace "${RUN_TAG}" \
      --owned-group "${OMNI_FLOW_PD_PREFILL_GROUP}" \
      --owned-group "${OMNI_FLOW_PD_DECODE_GROUP}" \
      --service-log "${RUN_DIR}/logs/service.log" \
      --redis-host "${RAY_HEAD_IP}" --redis-port "${REDIS_PORT}" \
      --redis-password "${REDIS_PASSWORD}" \
      --entry-host "${ENTRY_HOST:?resolved HTTP entry host is required}" --entry-port "${ENTRY_PORT}" \
      --expected-role "llm=$((OMNI_FLOW_DECODE_REPLICAS * OMNI_FLOW_DECODE_NODES))" \
      --expected-role "llm_prefill=$((OMNI_FLOW_PREFILL_REPLICAS * OMNI_FLOW_PREFILL_NODES))" \
      --timeout "${OMNI_FLOW_PD_READY_PROBE_TIMEOUT_S}" \
      --output "${output}" >/dev/null 2>&1; then
      echo "service lost role-level readiness during stability window" >&2
      return 1
    fi
    if [[ "${OMNI_FLOW_PD_USE_EXISTING_RAY}" != "1" ]]; then
      if ! "${PYTHON}" "${OWNED_HELPER}" check --marker "${HEAD_RAY_MARKER}" --expected-pids "${HEAD_RAY_PIDS}" \
         || ! timeout --signal=TERM --kill-after=2s 15s "${SSH[@]}" "${REMOTE_SSH}" \
              python3 "${OWNED_HELPER}" check --marker "${DECODE_RAY_MARKER}" --expected-pids "${DECODE_RAY_PIDS}"; then
        echo "run-owned Ray liveness could not be confirmed during stability window" >&2
        return 1
      fi
    fi
    printf '%s probe=%s ok\n' "$(date -Ins)" "${probes}" >>"${log}"
  done
  printf '%s stability_window_s=%s probes=%s passed\n' \
    "$(date -Ins)" "${window}" "${probes}" >>"${log}"
}

launch_service() {
  export OMNI_FLOW_PD_PREFILL_GROUP OMNI_FLOW_PD_DECODE_GROUP
  export OMNI_FLOW_GP_NAMESPACE PREFILL_IB DECODE_IB
  export OMNI_FLOW_MODEL_ROOT ENTRY_PORT OMNI_FLOW_WATERMARK_ENABLED
  export OMNI_FLOW_WATERMARK_MAX_SLOTS_PER_TASK
  export PREFILL_MC_GID_INDEX DECODE_MC_GID_INDEX
  # Keep diagnostic defaults while allowing uninstrumented performance runs.
  export OMNI_FLOW_TIMELINE_ENABLED="${OMNI_FLOW_TIMELINE_ENABLED:-true}"
  export OMNI_FLOW_REQUEST_TIMELINE_ENABLED="${OMNI_FLOW_REQUEST_TIMELINE_ENABLED:-true}"
  export OMNI_FLOW_LOG_DIR="${RUN_DIR}/logs/roles"
  export OMNI_FLOW_MM_RPC_DIAGNOSTICS="${OMNI_FLOW_MM_RPC_DIAGNOSTICS:-1}"
  export OMNI_FLOW_MM_RPC_SLOW_LOG="${OMNI_FLOW_MM_RPC_SLOW_LOG:-1}"
  export OMNI_FLOW_MM_RPC_SLOW_MS="${OMNI_FLOW_MM_RPC_SLOW_MS:-20}"
  export OMNI_FLOW_TRANSFER_DIAGNOSTICS="${OMNI_FLOW_TRANSFER_DIAGNOSTICS:-1}"
  export OMNI_FLOW_VERIFY_REMOTE_BYTES="${OMNI_FLOW_VERIFY_REMOTE_BYTES:-0}"
  # Ray normally collapses structurally similar actor stdout.  Transfer
  # diagnostics are one bounded record per physical batch; preserve every
  # record so percentile analysis is based on samples rather than a
  # "repeated Nx" summary line.  Keep a caller-provided allow regex intact.
  export RAY_DEDUP_LOGS_ALLOW_REGEX="${RAY_DEDUP_LOGS_ALLOW_REGEX:-\\[TRANSFER-DIAG\\]}"
  export OMNI_FLOW_ARCHITECTURES=DeepseekV2OmniTestForCausalLM

  # Preserve Python's real argv[0].  Replacing it with ``exec -a`` makes the
  # relocatable Python 3.11 runtime infer /install as its prefix and prevents
  # even the stdlib ``encodings`` module from loading.  Ownership is carried
  # in /proc/<pid>/environ instead.
  local redis_resource_args=()
  if [[ -n "${OMNI_FLOW_PD_REDIS_SERVICE:-}" ]]; then
    redis_resource_args=(
      --redis-mode resource --redis-master-ip "${RAY_HEAD_IP}"
      --redis-service "${OMNI_FLOW_PD_REDIS_SERVICE}"
      --redis-sentinel-port "${OMNI_FLOW_PD_REDIS_SENTINEL_PORT}"
      --redis-state-dir "${OMNI_FLOW_PD_REDIS_STATE_DIR}"
      --redis-sentinel "${RAY_HEAD_IP}:${OMNI_FLOW_PD_REDIS_SENTINEL_PORT}"
      --redis-sentinel "${DECODE_NODE_IP}:${OMNI_FLOW_PD_REDIS_SENTINEL_PORT}"
    )
  fi
  setsid env OMNI_FLOW_PD_SERVICE_MARKER="${RUN_TAG}-service" \
    OMNI_DEPLOYMENT_ID="${RUN_TAG}" \
    OMNI_FLOW_NODE_ID="${HEAD_NODE_ID}" \
    OMNI_FLOW_USE_CLUSTER_SCHEDULER=1 \
    "${PYTHON}" -m omni_flow.deploy.launch.cli serve \
    --graph-config "${GRAPH_CONFIG}" \
    --resource-config "${RESOURCE_CONFIG}" \
    --config-path "${APP_CONFIG}" \
    --redis-host "${RAY_HEAD_IP}" --redis-port "${REDIS_PORT}" \
    --redis-password "${REDIS_PASSWORD}" \
    "${redis_resource_args[@]}" \
    --ray-address "${RAY_HEAD_IP}:${RAY_PORT}" \
    --wait-timeout "${OMNI_FLOW_PD_LAUNCH_WAIT_TIMEOUT_S}" --no-daemon \
    >"${RUN_DIR}/logs/service.log" 2>&1 &
  SERVICE_PID=$!
  # ``setsid`` changes the child's process group asynchronously with respect
  # to ``$!``.  Sampling immediately can capture the launch shell's old PGID;
  # stop would then signal an unrelated/empty group while the service keeps
  # recreating Ray actors.  Wait until the marked child is its own group
  # leader and persist only that stable identity.
  SERVICE_PGID=""
  for _ in $(seq 1 100); do
    local launch_marker="" launch_pgid=""
    if [[ -r "/proc/${SERVICE_PID}/environ" ]]; then
      launch_marker="$(tr '\0' '\n' <"/proc/${SERVICE_PID}/environ" \
        | grep -F -x "OMNI_FLOW_PD_SERVICE_MARKER=${RUN_TAG}-service" || true)"
      launch_pgid="$(ps -o pgid= -p "${SERVICE_PID}" | tr -d ' ')"
    fi
    if [[ -n "${launch_marker}" \
          && "${launch_pgid}" == "${SERVICE_PID}" ]]; then
      SERVICE_PGID="${launch_pgid}"
      break
    fi
    sleep 0.05
  done
  if [[ -z "${SERVICE_PGID}" ]]; then
    local launch_marker=""
    launch_marker="$(tr '\0' '\n' <"/proc/${SERVICE_PID}/environ" 2>/dev/null \
      | grep -F -x "OMNI_FLOW_PD_SERVICE_MARKER=${RUN_TAG}-service" || true)"
    if [[ -n "${launch_marker}" ]]; then
      kill -TERM "${SERVICE_PID}" 2>/dev/null || true
    fi
    echo "service did not establish its run-owned process group" >&2
    return 1
  fi
  write_state

  local deadline=$((SECONDS + OMNI_FLOW_PD_START_TIMEOUT_S))
  local readiness_output="${RUN_DIR}/service_readiness.json"
  local readiness_rc=1
  while (( SECONDS < deadline )); do
    if "${PYTHON}" "${SERVICE_READINESS_HELPER}" \
      --cluster-namespace "${RUN_TAG}" \
      --owned-group "${OMNI_FLOW_PD_PREFILL_GROUP}" \
      --owned-group "${OMNI_FLOW_PD_DECODE_GROUP}" \
      --service-log "${RUN_DIR}/logs/service.log" \
      --redis-host "${RAY_HEAD_IP}" --redis-port "${REDIS_PORT}" \
      --redis-password "${REDIS_PASSWORD}" \
      --entry-role entry --entry-port "${ENTRY_PORT}" \
      --expected-role "llm=$((OMNI_FLOW_DECODE_REPLICAS * OMNI_FLOW_DECODE_NODES))" \
      --expected-role "llm_prefill=$((OMNI_FLOW_PREFILL_REPLICAS * OMNI_FLOW_PREFILL_NODES))" \
      --timeout "${OMNI_FLOW_PD_READY_PROBE_TIMEOUT_S}" \
      --output "${readiness_output}" \
      >/dev/null 2>&1; then
      ENTRY_HOST="$("${PYTHON}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["entry"]["host"])' "${readiness_output}")"
      export ENTRY_HOST
      write_state
      echo "service readiness gate passed: Entry healthy; llm and llm_prefill routable"
      if ! run_service_stability_gate; then
        return 1
      fi
      echo "service stability gate passed: ${OMNI_FLOW_PD_STABILITY_WINDOW_S}s"
      return 0
    else
      readiness_rc=$?
    fi
    if (( readiness_rc == 2 )); then
      echo "actor startup failure detected; inspect ${readiness_output} and ${RUN_DIR}/logs/service.log" >&2
      sed -n '1,240p' "${readiness_output}" >&2 || true
      return 1
    fi
    if ! kill -0 "${SERVICE_PID}" 2>/dev/null; then
      echo "service exited during startup; inspect ${RUN_DIR}/logs/service.log" >&2
      return 1
    fi
    sleep 3
  done
  echo "service roles did not become fully routable before timeout; inspect ${readiness_output}" >&2
  sed -n '1,240p' "${readiness_output}" >&2 || true
  return 1
}

start_run() {
  set_topology "${TOPOLOGY_ARG}"
  set_topology_ports "${TOPOLOGY_ARG}"
  TOPOLOGY="${TOPOLOGY_ARG}"
  if [[ -e "${ACTIVE_STATE}" ]]; then
    echo "active state already exists: ${ACTIVE_STATE}; inspect status then stop it" >&2
    return 1
  fi
  local generated_id
  generated_id="${TOPOLOGY_ARG}-$(date -u +%Y%m%dT%H%M%SZ)-$$"
  RUN_ID="$(sanitize "${RUN_ID_ARG:-${generated_id}}")"
  RUN_TAG="omni_flow_pd_${RUN_ID}_${TOPOLOGY}"
  if [[ -n "${OMNI_FLOW_PD_REDIS_SERVICE:-}" ]]; then
    : "${OMNI_FLOW_PD_REDIS_PASSWORD:?shared resource Redis requires its existing password}"
    : "${OMNI_FLOW_PD_REDIS_SENTINEL_PORT:?shared resource Redis requires its Sentinel port}"
    : "${OMNI_FLOW_PD_REDIS_STATE_DIR:?shared resource Redis requires its node-local state root}"
  fi
  if [[ -z "${REDIS_PASSWORD}" ]]; then
    REDIS_PASSWORD="$("${PYTHON}" -c 'import secrets; print(secrets.token_hex(32))')"
  fi
  RUN_DIR="${OMNI_FLOW_PD_RUN_ROOT}/${RUN_ID}"
  RUN_STATUS="starting"
  OMNI_FLOW_PD_PREFILL_GROUP="pd_prefill_${RUN_ID}_${TOPOLOGY}"
  OMNI_FLOW_PD_DECODE_GROUP="pd_decode_${RUN_ID}_${TOPOLOGY}"
  OMNI_FLOW_GP_NAMESPACE="pd2n_${RUN_ID}_${TOPOLOGY}"
  # MemoryManager derives an AF_UNIX path from the complete group namespace.
  # Reject an over-limit path before creating RUN_DIR, starting Ray, probing
  # MR, or allocating any tmp chunk.  The namespace is never shortened/hashed.
  validate_derived_ipc_paths
  # Ray appends a long session/sockets suffix below --temp-dir. Embedding the
  # full run id can exceed Linux's 107-byte AF_UNIX path limit before plasma
  # starts. Keep the readable id in artifacts and use a short digest for the
  # run-owned Ray roots.
  local marker_digest
  marker_digest="$("${PYTHON}" -c \
    'import hashlib,sys; print(hashlib.sha256(sys.argv[1].encode()).hexdigest()[:12])' \
    "${RUN_TAG}")"
  HEAD_RAY_MARKER="/tmp/ofpd_${marker_digest}_p"
  DECODE_RAY_MARKER="/tmp/ofpd_${marker_digest}_d"
  HEAD_AGENT_MARKER="/tmp/ofpd_${marker_digest}_na_p"
  DECODE_AGENT_MARKER="/tmp/ofpd_${marker_digest}_na_d"
  HEAD_NODE_ID="ofpd_${marker_digest}_prefill"
  DECODE_NODE_ID="ofpd_${marker_digest}_decode"
  REDIS_PID=""; REDIS_START_TICKS=""; SERVICE_PID=""; SERVICE_PGID=""
  HEAD_RAY_PIDS=""; DECODE_RAY_PIDS=""; HEAD_AGENT_PIDS=""; DECODE_AGENT_PIDS=""
  export OMNI_FLOW_MODEL_ROOT

  if [[ -e "${RUN_DIR}" ]]; then
    echo "run artifact directory already exists; choose a new run-id: ${RUN_DIR}" >&2
    return 1
  fi
  mkdir -p "${RUN_DIR}/logs/roles/prefill" "${RUN_DIR}/logs/roles/decode"
  # The two SSH accounts have different numeric UIDs on the shared NFS.  Role
  # and Memory Manager actors on either host write below this fresh, run-owned
  # subtree, so grant cross-host creation only here.  Parent/artifact/config
  # directories keep their normal permissions.
  chmod 0777 -- \
    "${RUN_DIR}/logs/roles" \
    "${RUN_DIR}/logs/roles/prefill" \
    "${RUN_DIR}/logs/roles/decode"
  PREFLIGHT_OUTPUT="${RUN_DIR}/preflight.json" run_preflight
  cp "${GRAPH_CONFIG}" "${RESOURCE_CONFIG}" "${APP_CONFIG}" \
    "${SCRIPT_DIR}/pd.env.example" "${SCRIPT_DIR}/run_pd.sh" \
    "${SCRIPT_DIR}/benchmark_pd.py" "${SCRIPT_DIR}/analyze_pd_logs.py" \
    "${SCRIPT_DIR}/pd_preflight.py" "${LAYOUT_EVIDENCE_HELPER}" "${SERVICE_READINESS_HELPER}" \
    "${IPC_PATH_GUARD}" \
    "${SCRIPT_DIR}/PD_RESULT_TEMPLATE.md" \
    "${RUN_DIR}/"
  write_state

  if ! start_owned_redis; then
    RUN_STATUS="failed_redis_start"; write_state
    stop_owned_redis
    return 1
  fi
  write_state

  if [[ "${OMNI_FLOW_PD_USE_EXISTING_RAY}" != "1" ]]; then
    if ! start_head_ray; then
      RUN_STATUS="failed_head_start"; write_state
      stop_run
      return 1
    fi
    HEAD_RAY_PIDS="$(record_pids "${HEAD_RAY_MARKER}")"
    if [[ -z "${HEAD_RAY_PIDS}" ]]; then
      RUN_STATUS="failed_head_ownership"; write_state
      echo "no head Ray PID carries ${HEAD_RAY_MARKER}" >&2
      stop_run
      return 1
    fi
    write_state

    if ! start_decode_ray; then
      RUN_STATUS="failed_decode_start"; write_state
      stop_run
      return 1
    fi
    DECODE_RAY_PIDS="$(record_remote_pids "${DECODE_RAY_MARKER}")"
    if [[ -z "${DECODE_RAY_PIDS}" ]]; then
      RUN_STATUS="failed_decode_ownership"; write_state
      stop_run
      return 1
    fi
    write_state
  fi

  if ! wait_cluster; then
    RUN_STATUS="failed_cluster_start"; write_state
    stop_run
    return 1
  fi
  if [[ "${OMNI_FLOW_PD_USE_EXISTING_RAY}" != "1" ]] \
      && ! run_owned_cluster_runtime_preflight; then
    RUN_STATUS="failed_runtime_preflight"; write_state
    stop_run
    return 1
  fi
  if ! start_head_node_agent; then
    RUN_STATUS="failed_head_agent_start"; write_state
    stop_run
    return 1
  fi
  if ! start_decode_node_agent; then
    RUN_STATUS="failed_decode_agent_start"; write_state
    stop_run
    return 1
  fi
  if ! wait_node_agents; then
    RUN_STATUS="failed_node_agents_ready"; write_state
    stop_run
    return 1
  fi
  HEAD_AGENT_PIDS="$(record_pids "${HEAD_AGENT_MARKER}" 2>/dev/null || true)"
  DECODE_AGENT_PIDS="$(record_remote_pids "${DECODE_AGENT_MARKER}" 2>/dev/null || true)"
  write_state
  if ! launch_service; then
    RUN_STATUS="failed_service_start"; write_state
    stop_run
    return 1
  fi
  RUN_STATUS="running"
  write_state
  echo "run=${RUN_ID} topology=${TOPOLOGY_ARG} entry=http://${ENTRY_HOST:?resolved HTTP entry host is required}:${ENTRY_PORT}/v1/chat/completions"
  echo "artifacts=${RUN_DIR}"
}

collect_logs() {
  mkdir -p "${RUN_DIR}/logs/ray_head" "${RUN_DIR}/logs/ray_decode" "${RUN_DIR}/logs/roles/decode_remote"
  # Ray is still writing these files while benchmark snapshots are collected.
  # Keep collection best-effort and bounded: a stale SSH/tar stream must not
  # block the next warmup or measured benchmark indefinitely.
  timeout --signal=TERM --kill-after=2s 30s \
    cp -a "${HEAD_RAY_MARKER}/session_latest/logs/." \
      "${RUN_DIR}/logs/ray_head/" 2>/dev/null || true
  timeout --signal=TERM --kill-after=2s 30s \
    "${SSH[@]}" "${REMOTE_SSH}" \
      tar -C "${DECODE_RAY_MARKER}/session_latest" -cf - logs 2>/dev/null |
    timeout --signal=TERM --kill-after=2s 30s \
      tar -C "${RUN_DIR}/logs/ray_decode" --strip-components=1 -xf - \
        2>/dev/null || true
  timeout --signal=TERM --kill-after=2s 30s \
    "${SSH[@]}" "${REMOTE_SSH}" \
      tar -C "${RUN_DIR}/logs/roles" -cf - decode 2>/dev/null |
    timeout --signal=TERM --kill-after=2s 30s \
      tar -C "${RUN_DIR}/logs/roles/decode_remote" --strip-components=1 -xf - \
        2>/dev/null || true
}

stop_service() {
  [[ -n "${SERVICE_PID:-}" ]] || return 0
  local service_marker=""
  if [[ -r "/proc/${SERVICE_PID}/environ" ]]; then
    service_marker="$(tr '\0' '\n' <"/proc/${SERVICE_PID}/environ" \
      | grep -F -x "OMNI_FLOW_PD_SERVICE_MARKER=${RUN_TAG}-service" || true)"
  fi
  if [[ -z "${service_marker}" ]]; then
    echo "service pid ${SERVICE_PID} no longer carries run marker; skipped" >&2
    return 0
  fi
  # Re-resolve the process group after validating the unique run marker.  The
  # saved value is evidence, not authority: an early launch-time sample from
  # an older harness may contain the parent shell's PGID.  Group signalling is
  # allowed only when the marked service is the group leader; otherwise fall
  # back to the exact validated PID and never risk another process group.
  local live_pgid=""
  live_pgid="$(ps -o pgid= -p "${SERVICE_PID}" | tr -d ' ')"
  if [[ "${live_pgid}" == "${SERVICE_PID}" ]]; then
    if [[ -n "${SERVICE_PGID:-}" && "${SERVICE_PGID}" != "${live_pgid}" ]]; then
      echo "service pgid changed ${SERVICE_PGID}->${live_pgid}; using live run-owned group" >&2
    fi
    kill -TERM -- "-${live_pgid}" 2>/dev/null || true
  else
    echo "service pid ${SERVICE_PID} is not a process-group leader; signalling exact pid" >&2
    kill -TERM "${SERVICE_PID}" 2>/dev/null || true
  fi
  local deadline=$((SECONDS + 30))
  while kill -0 "${SERVICE_PID}" 2>/dev/null && (( SECONDS < deadline )); do
    sleep 1
  done
  if kill -0 "${SERVICE_PID}" 2>/dev/null; then
    service_marker="$(tr '\0' '\n' <"/proc/${SERVICE_PID}/environ" 2>/dev/null \
      | grep -F -x "OMNI_FLOW_PD_SERVICE_MARKER=${RUN_TAG}-service" || true)"
    if [[ -n "${service_marker}" ]]; then
      live_pgid="$(ps -o pgid= -p "${SERVICE_PID}" | tr -d ' ')"
      if [[ "${live_pgid}" == "${SERVICE_PID}" ]]; then
        kill -KILL -- "-${live_pgid}" 2>/dev/null || true
      else
        kill -KILL "${SERVICE_PID}" 2>/dev/null || true
      fi
    fi
  fi
}

cleanup_ray_objects() {
  if [[ -z "${SERVICE_PID:-}" && -z "${HEAD_RAY_PIDS:-}" \
        && -z "${DECODE_RAY_PIDS:-}" ]]; then
    printf '{"groups":["%s","%s"],"skipped":"Ray/service never started"}\n' \
      "${OMNI_FLOW_PD_PREFILL_GROUP}" "${OMNI_FLOW_PD_DECODE_GROUP}" \
      >"${RUN_DIR}/logs/ray_object_cleanup.json"
    return 0
  fi
  timeout --signal=TERM --kill-after=2s 15s \
    "${PYTHON}" "${RAY_CLEANUP_HELPER}" cleanup \
    --address "${RAY_HEAD_IP}:${RAY_PORT}" \
    --prefill-group "${OMNI_FLOW_PD_PREFILL_GROUP}" \
    --decode-group "${OMNI_FLOW_PD_DECODE_GROUP}" \
    >"${RUN_DIR}/logs/ray_object_cleanup.json" 2>&1 || true
}

stop_run() {
  if [[ -z "${RUN_ID:-}" ]]; then
    load_state
  fi
  RUN_STATUS="stopping"
  write_state
  collect_logs
  stop_service
  stop_node_agents
  cleanup_ray_objects
  # Ray spawns the raylet and agents after ``ray start`` returns.  The first
  # ownership snapshot therefore cannot be the final termination allowlist.
  # Refresh only from the same exact run marker after the service and actors
  # are stopped, then merge with the recorded evidence before signalling.
  local live_head_pids=""
  local live_decode_pids=""
  live_head_pids="$(record_pids "${HEAD_RAY_MARKER}" 2>/dev/null || true)"
  live_decode_pids="$(record_remote_pids "${DECODE_RAY_MARKER}" 2>/dev/null || true)"
  HEAD_RAY_PIDS="$(merge_pid_lists "${HEAD_RAY_PIDS:-}" "${live_head_pids}")"
  DECODE_RAY_PIDS="$(merge_pid_lists "${DECODE_RAY_PIDS:-}" "${live_decode_pids}")"
  if [[ -n "${HEAD_RAY_PIDS:-}" ]]; then
    "${PYTHON}" "${OWNED_HELPER}" terminate \
      --marker "${HEAD_RAY_MARKER}" --expected-pids "${HEAD_RAY_PIDS}" \
      >"${RUN_DIR}/logs/ray_head_stop.json" 2>&1 || true
  else
    printf '{"marker":"%s","processes":[],"skipped":"no run-owned Ray processes"}\n' \
      "${HEAD_RAY_MARKER}" >"${RUN_DIR}/logs/ray_head_stop.json"
  fi
  if [[ -n "${DECODE_RAY_PIDS:-}" ]]; then
    timeout --signal=TERM --kill-after=2s 30s \
      "${SSH[@]}" "${REMOTE_SSH}" python3 "${OWNED_HELPER}" terminate \
      --marker "${DECODE_RAY_MARKER}" --expected-pids "${DECODE_RAY_PIDS}" \
      >"${RUN_DIR}/logs/ray_decode_stop.json" 2>&1 || true
  else
    # With an explicitly reused Ray cluster there is no run-owned remote PID.
    # Do not send an empty argv value through ssh (the remote shell drops it
    # and argparse reports a false cleanup failure); record an explicit no-op.
    printf '{"marker":"%s","processes":[],"skipped":"no run-owned Ray processes"}\n' \
      "${DECODE_RAY_MARKER}" >"${RUN_DIR}/logs/ray_decode_stop.json"
  fi
  local cleanup_failed=0
  if [[ "${OMNI_FLOW_PD_USE_EXISTING_RAY}" != "1" ]]; then
    # Ray's client-server process can outlive the raylet SIGTERM for slightly
    # more than 30 seconds while it drains gRPC workers.  Keep the check
    # fail-closed, but allow the measured shutdown tail before declaring a
    # leaked run-owned cluster.
    wait_ray_ports_released "${RAY_HEAD_IP}" 60 || cleanup_failed=1
    wait_ray_ports_released "${DECODE_NODE_IP}" 60 || cleanup_failed=1
  fi
  if ! stop_owned_redis; then
    cleanup_failed=1
  fi
  collect_logs
  RUN_STATUS="stopped"
  write_state
  cp "${ACTIVE_STATE}" "${RUN_DIR}/state.final.env"
  rm -f -- "${ACTIVE_STATE}"
  echo "stopped only run-owned objects for ${RUN_ID}; artifacts kept at ${RUN_DIR}"
  if (( cleanup_failed != 0 )); then
    echo "run-owned Ray or Redis resources did not release cleanly" >&2
    return 1
  fi
}

status_run() {
  load_state
  echo "run=${RUN_ID} status=${RUN_STATUS} topology=${TOPOLOGY}"
  echo "groups=${OMNI_FLOW_PD_PREFILL_GROUP},${OMNI_FLOW_PD_DECODE_GROUP}"
  echo "service_pid=${SERVICE_PID:-none}"
  if [[ -n "${SERVICE_PID:-}" ]] && kill -0 "${SERVICE_PID}" 2>/dev/null; then
    echo "service=alive"
  else
    echo "service=not-running"
  fi
  "${PYTHON}" "${OWNED_HELPER}" list --marker "${HEAD_RAY_MARKER}"
  "${SSH[@]}" "${REMOTE_SSH}" python3 "${OWNED_HELPER}" list \
    --marker "${DECODE_RAY_MARKER}"
  "${PYTHON}" "${RAY_CLEANUP_HELPER}" list \
    --address "${RAY_HEAD_IP}:${RAY_PORT}" \
    --prefill-group "${OMNI_FLOW_PD_PREFILL_GROUP}" \
    --decode-group "${OMNI_FLOW_PD_DECODE_GROUP}" || true
}

benchmark_run() {
  load_state
  [[ "${RUN_STATUS}" == "running" ]] || {
    echo "active run is not running: ${RUN_STATUS}" >&2; return 1;
  }
  # State is evidence, not liveness. Revalidate the entry and both role
  # endpoints immediately before accepting any benchmark request.
  if ! "${PYTHON}" "${SERVICE_READINESS_HELPER}" \
    --cluster-namespace "${RUN_TAG}" \
      --owned-group "${OMNI_FLOW_PD_PREFILL_GROUP}" \
      --owned-group "${OMNI_FLOW_PD_DECODE_GROUP}" \
      --service-log "${RUN_DIR}/logs/service.log" \
    --redis-host "${RAY_HEAD_IP}" --redis-port "${REDIS_PORT}" \
    --redis-password "${REDIS_PASSWORD}" \
    --entry-host "${ENTRY_HOST:?resolved HTTP entry host is required}" --entry-port "${ENTRY_PORT}" \
    --expected-role "llm=$((OMNI_FLOW_DECODE_REPLICAS * OMNI_FLOW_DECODE_NODES))" \
    --expected-role "llm_prefill=$((OMNI_FLOW_PREFILL_REPLICAS * OMNI_FLOW_PREFILL_NODES))" \
    --timeout "${OMNI_FLOW_PD_READY_PROBE_TIMEOUT_S}" \
    --output "${RUN_DIR}/benchmark_readiness.json" >/dev/null 2>&1; then
    echo "benchmark refused: fresh service readiness failed" >&2
    return 2
  fi
  # Capture actual sealed layouts before measurement. A TP width change does
  # not imply KV resharding when every rank stores the same physical view.
  REDIS_PASSWORD="${REDIS_PASSWORD}" "${PYTHON}" "${LAYOUT_EVIDENCE_HELPER}" collect \
    --run-dir "${RUN_DIR}" --redis-host "${RAY_HEAD_IP}" --redis-port "${REDIS_PORT}" \
    --namespace "${OMNI_FLOW_GP_NAMESPACE}" \
    --cluster-namespace "${RUN_TAG}" --remote-node-ip "${DECODE_NODE_IP}" \
    --prefill-group "${OMNI_FLOW_PD_PREFILL_GROUP}" --decode-group "${OMNI_FLOW_PD_DECODE_GROUP}" \
    --remote "${REMOTE_SSH}" --python-overlay "${OMNI_FLOW_PD_PYTHON_OVERLAY}" \
    --remote-python "${OMNI_FLOW_PD_REMOTE_PYTHON_BIN:-${PYTHON}}" \
    >"${RUN_DIR}/layout_evidence_collection.log" 2>&1 || {
      echo "benchmark refused: native layout evidence collection failed" >&2
      return 2
    }
  local output="${RUN_DIR}/benchmark.json"
  local failure_diagnostic="${RUN_DIR}/benchmark_failure.json"
  local service_log="${RUN_DIR}/logs/service.log"
  local service_log_offset=0
  if [[ -f "${service_log}" ]]; then
    service_log_offset="$(stat --format='%s' -- "${service_log}")"
  fi
  local decode_agent_log_offset=0
  decode_agent_log_offset="$("${SSH[@]}" "${REMOTE_SSH}" \
    "stat --format='%s' -- '${RUN_DIR}/logs/roles/decode/node_agent.log' 2>/dev/null || echo 0" \
    2>/dev/null | tr -dc '0-9')"
  decode_agent_log_offset="${decode_agent_log_offset:-0}"
  # Request failure monitoring must start at this invocation's exact byte
  # offset.  Transfer-path qualification may intentionally cover a wider
  # warmup+measurement window: a warmup can be the only cold request which
  # executes TP permutation before the measured phase reuses that layout and
  # cache.  The CI example captures the shared window once and passes it to
  # both benchmark invocations through this opt-in override.
  local analysis_log_offset="${OMNI_FLOW_PD_ANALYSIS_LOG_OFFSET:-${service_log_offset}}"
  case "${analysis_log_offset}" in
    ''|*[!0-9]*)
      echo "OMNI_FLOW_PD_ANALYSIS_LOG_OFFSET must be a non-negative integer" >&2
      return 2
      ;;
  esac
  local decode_analysis_log_offset="${OMNI_FLOW_PD_DECODE_AGENT_LOG_OFFSET:-${decode_agent_log_offset}}"
  if [[ -z "${OMNI_FLOW_PD_DECODE_AGENT_LOG_OFFSET:-}" && "${analysis_log_offset}" == "0" ]]; then
    decode_analysis_log_offset=0
  fi
  local benchmark_rc=0
  "${PYTHON}" "${SCRIPT_DIR}/benchmark_pd.py" \
    --url "http://${ENTRY_HOST:?resolved HTTP entry host is required}:${ENTRY_PORT}/v1/chat/completions" \
    --requests "${OMNI_FLOW_PD_REQUESTS:-512}" \
    --concurrency "${OMNI_FLOW_PD_CONCURRENCY:-8}" \
    --workload-profile "${OMNI_FLOW_PD_WORKLOAD_PROFILE:-stress}" \
    --request-index-offset "${OMNI_FLOW_PD_REQUEST_INDEX_OFFSET:-0}" \
    --synthetic-repetitions "${OMNI_FLOW_PD_SYNTHETIC_REPETITIONS:-128}" \
    --max-new-tokens "${OMNI_FLOW_PD_MAX_NEW_TOKENS:-64}" \
    --timeout "${OMNI_FLOW_PD_REQUEST_TIMEOUT_S:-300}" \
    --run-id "${RUN_ID}" --topology "${TOPOLOGY}" \
    --output "${output}" --timeline \
    --service-log "${service_log}" \
    --service-log-offset "${service_log_offset}" \
    --service-log-poll-interval \
      "${OMNI_FLOW_PD_SERVICE_LOG_POLL_INTERVAL_S:-0.1}" \
    --failure-drain-grace \
      "${OMNI_FLOW_PD_FAILURE_DRAIN_GRACE_S:-10}" \
    --failure-diagnostic-output "${failure_diagnostic}" \
    "$@" || benchmark_rc=$?
  collect_logs
  local analysis_rc=0
  local -a transfer_evidence_args=()
  case "${OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE:-1}" in
    1|true|TRUE|yes|YES|on|ON)
      transfer_evidence_args=(--require-remote-copy --require-layout-transfer
        --source-ranks "$((OMNI_FLOW_PREFILL_PP * OMNI_FLOW_PREFILL_TP * OMNI_FLOW_PREFILL_REPLICAS))"
        --target-ranks "$((OMNI_FLOW_DECODE_PP * OMNI_FLOW_DECODE_TP * OMNI_FLOW_DECODE_REPLICAS))")
      ;;
    0|false|FALSE|no|NO|off|OFF)
      ;;
    *)
      echo "invalid OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE="\
"${OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE}; expected boolean" >&2
      analysis_rc=2
      ;;
  esac
  if [[ "${OMNI_FLOW_VERIFY_REMOTE_BYTES:-0}" == 1 ]]; then
    transfer_evidence_args+=(--require-remote-integrity)
  fi
  "${PYTHON}" "${SCRIPT_DIR}/analyze_pd_logs.py" "${RUN_DIR}" \
    --resource "${RUN_DIR}/$(basename "${RESOURCE_CONFIG}")" \
    --expected-strict-groups "${OMNI_FLOW_PD_EXPECTED_STRICT_GROUPS}" \
    --output "${RUN_DIR}/analysis.json" \
    --service-log-offset "${analysis_log_offset}" \
    --decode-agent-log-offset "${decode_analysis_log_offset}" \
    "${transfer_evidence_args[@]}" || analysis_rc=$?
  if (( benchmark_rc != 0 )); then
    return "${benchmark_rc}"
  fi
  return "${analysis_rc}"
}

analyze_run() {
  load_state
  collect_logs
  local -a integrity=()
  if [[ "${OMNI_FLOW_VERIFY_REMOTE_BYTES:-0}" == 1 ]]; then
    integrity=(--require-remote-integrity)
  fi
  "${PYTHON}" "${SCRIPT_DIR}/analyze_pd_logs.py" "${RUN_DIR}" \
    --resource "${RUN_DIR}/$(basename "${RESOURCE_CONFIG}")" \
    --expected-strict-groups "${OMNI_FLOW_PD_EXPECTED_STRICT_GROUPS}" \
    --output "${RUN_DIR}/analysis.json" "${integrity[@]}"
}

case "${ACTION}" in
  preflight) run_preflight ;;
  start) start_run ;;
  benchmark) shift $(( $# >= 3 ? 3 : $# )); benchmark_run "$@" ;;
  analyze) analyze_run ;;
  status) status_run ;;
  stop) load_state; stop_run ;;
  help|-h|--help) usage ;;
  *) usage >&2; exit 2 ;;
esac
