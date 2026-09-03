#!/usr/bin/env bash
# Safe two-host DeepSeek-V2 PD benchmark orchestrator.
#
# Every mutable object carries RUN_TAG. Cleanup validates that marker before it
# signals a recorded PID and removes only the two run-owned Ray resource groups.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

# CI/SSH shells are non-interactive and must not depend on a previously
# activated virtualenv.  Put the explicitly selected interpreter first before
# create_env.sh resolves and freezes PYTHON.
OMNI_FLOW_PD_PYTHON_BIN="${OMNI_FLOW_PD_PYTHON_BIN:-}"
OMNI_FLOW_PD_REMOTE_PYTHON_BIN="${OMNI_FLOW_PD_REMOTE_PYTHON_BIN:-${OMNI_FLOW_PD_PYTHON_BIN}}"
if [[ -n "${OMNI_FLOW_PD_PYTHON_BIN}" ]]; then
  [[ -x "${OMNI_FLOW_PD_PYTHON_BIN}" ]] || {
    echo "OMNI_FLOW_PD_PYTHON_BIN is not executable: ${OMNI_FLOW_PD_PYTHON_BIN}" >&2
    exit 2
  }
  export PATH="$(dirname "${OMNI_FLOW_PD_PYTHON_BIN}"):${PATH}"
  # create_env.sh preserves a virtualenv entry path only when this explicit
  # variable is set; otherwise it resolves the symlink to the base interpreter
  # and loses the virtualenv site-packages.
  export OMNI_FLOW_PYTHON_BIN="${OMNI_FLOW_PYTHON_BIN:-${OMNI_FLOW_PD_PYTHON_BIN}}"
fi

# shellcheck disable=SC1091
source "${PROJECT_ROOT}/omni_flow/deploy/create_env.sh"

OMNI_FLOW_PD_PYTHON_OVERLAY="${OMNI_FLOW_PD_PYTHON_OVERLAY:-/tmp/omni_pd_py_overlay_20260816_v2}"
if [[ -d "${OMNI_FLOW_PD_PYTHON_OVERLAY}" ]]; then
  export PYTHONPATH="${OMNI_FLOW_PD_PYTHON_OVERLAY}${PYTHONPATH:+:${PYTHONPATH}}"
fi
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

# The runtime preflight runs inside freshly started Ray workers before role
# actor env is injected. Keep both daemons on the same IPC implementation.
export __OMNI_FLOW_USE_RUST_ZMQ_IPC_CLIENT__="${__OMNI_FLOW_USE_RUST_ZMQ_IPC_CLIENT__:-0}"
export __OMNI_FLOW_USE_RUST_ZMQ_IPC_SERVER__="${__OMNI_FLOW_USE_RUST_ZMQ_IPC_SERVER__:-0}"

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
BASE_ENTRY_PORT="${ENTRY_PORT:-8181}"
RAY_PORT="${BASE_RAY_PORT}"
REDIS_PORT="${BASE_REDIS_PORT}"
ENTRY_PORT="${BASE_ENTRY_PORT}"
PREFILL_IB="${PREFILL_IB:-mlx5_5}"
DECODE_IB="${DECODE_IB:-mlx5_1}"
OMNI_FLOW_MODEL_ROOT="${OMNI_FLOW_MODEL_ROOT:-}"
OMNI_FLOW_PD_RUN_ROOT="${OMNI_FLOW_PD_RUN_ROOT:-${SCRIPT_DIR}/runs}"
# The PD harness enables safe-only maintenance by default.  Production still
# defaults to disabled globally; this resource is strict-metadata on both
# sides, and the runtime skips any L1 victim that would remove the last
# complete remote provider.
OMNI_FLOW_WATERMARK_ENABLED="${OMNI_FLOW_WATERMARK_ENABLED:-true}"
OMNI_FLOW_PD_RAY_GPUS_PER_HOST="${OMNI_FLOW_PD_RAY_GPUS_PER_HOST:-2}"
OMNI_FLOW_PD_RAY_CPUS_PER_HOST="${OMNI_FLOW_PD_RAY_CPUS_PER_HOST:-16}"
OMNI_FLOW_PD_OBJECT_STORE_MEMORY_BYTES="${OMNI_FLOW_PD_OBJECT_STORE_MEMORY_BYTES:-2147483648}"
OMNI_FLOW_PD_START_TIMEOUT_S="${OMNI_FLOW_PD_START_TIMEOUT_S:-900}"
OMNI_FLOW_PD_READY_PROBE_TIMEOUT_S="${OMNI_FLOW_PD_READY_PROBE_TIMEOUT_S:-2}"
OMNI_FLOW_PD_STABILITY_WINDOW_S="${OMNI_FLOW_PD_STABILITY_WINDOW_S:-90}"
OMNI_FLOW_PD_STABILITY_INTERVAL_S="${OMNI_FLOW_PD_STABILITY_INTERVAL_S:-10}"
OMNI_FLOW_PD_USE_EXISTING_RAY="${OMNI_FLOW_PD_USE_EXISTING_RAY:-1}"
PREFILL_MC_GID_INDEX="${PREFILL_MC_GID_INDEX:-7}"
DECODE_MC_GID_INDEX="${DECODE_MC_GID_INDEX:-11}"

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
SERVICE_READINESS_HELPER="${SCRIPT_DIR}/pd_service_readiness.py"
IPC_PATH_GUARD="${SCRIPT_DIR}/pd_ipc_path_guard.py"
ACTIVE_STATE="${OMNI_FLOW_PD_RUN_ROOT}/active.env"

SSH=(
  ssh -o BatchMode=yes -o ConnectTimeout=10
)
if [[ -n "${OMNI_FLOW_PD_SSH_IDENTITY:-}" ]]; then
  SSH+=(-i "${OMNI_FLOW_PD_SSH_IDENTITY}")
fi
if [[ -n "${OMNI_FLOW_PD_SSH_KNOWN_HOSTS:-}" ]]; then
  SSH+=(
    -o StrictHostKeyChecking=yes
    -o "UserKnownHostsFile=${OMNI_FLOW_PD_SSH_KNOWN_HOSTS}"
  )
else
  SSH+=(-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null)
fi

usage() {
  cat <<'EOF'
Usage:
  run_pd.sh preflight [p1d1|p1d2|p2d1]
  run_pd.sh start     [p1d1|p1d2|p2d1] [run-id]
  run_pd.sh benchmark [p1d1|p1d2|p2d1] [ignored-run-id]
  run_pd.sh analyze
  run_pd.sh status
  run_pd.sh stop

The benchmark/analyze/status/stop actions use runs/active.env. Only one active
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
  case "$1" in
    p1d1)
      OMNI_FLOW_PREFILL_REPLICAS=1
      OMNI_FLOW_PREFILL_TP=2
      OMNI_FLOW_DECODE_REPLICAS=1
      OMNI_FLOW_DECODE_TP=2
      OMNI_FLOW_PD_EXPECTED_STRICT_GROUPS=2
      ;;
    p1d2)
      OMNI_FLOW_PREFILL_REPLICAS=1
      OMNI_FLOW_PREFILL_TP=2
      OMNI_FLOW_DECODE_REPLICAS=2
      OMNI_FLOW_DECODE_TP=1
      OMNI_FLOW_PD_EXPECTED_STRICT_GROUPS=2
      ;;
    p2d1)
      OMNI_FLOW_PREFILL_REPLICAS=2
      OMNI_FLOW_PREFILL_TP=1
      OMNI_FLOW_DECODE_REPLICAS=1
      OMNI_FLOW_DECODE_TP=2
      OMNI_FLOW_PD_EXPECTED_STRICT_GROUPS=2
      ;;
    *)
      echo "topology must be p1d1, p1d2, or p2d1, got: $1" >&2
      return 2
      ;;
  esac
  export \
    OMNI_FLOW_PREFILL_REPLICAS OMNI_FLOW_PREFILL_TP \
    OMNI_FLOW_DECODE_REPLICAS OMNI_FLOW_DECODE_TP \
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
    *) echo "unsupported topology for port allocation: $1" >&2; return 2 ;;
  esac
  local offset=$((multiplier * TOPOLOGY_PORT_STRIDE))
  RAY_PORT=$((BASE_RAY_PORT + offset))
  REDIS_PORT=$((BASE_REDIS_PORT + offset))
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
    OMNI_FLOW_PREFILL_REPLICAS OMNI_FLOW_PREFILL_TP \
    OMNI_FLOW_DECODE_REPLICAS OMNI_FLOW_DECODE_TP \
    OMNI_FLOW_PD_EXPECTED_STRICT_GROUPS \
    OMNI_FLOW_PD_PREFILL_GROUP OMNI_FLOW_PD_DECODE_GROUP \
    OMNI_FLOW_GP_NAMESPACE REDIS_PID REDIS_START_TICKS SERVICE_PID SERVICE_PGID \
    HEAD_RAY_MARKER DECODE_RAY_MARKER HEAD_RAY_PIDS DECODE_RAY_PIDS \
    RAY_HEAD_IP DECODE_NODE_IP RAY_PORT REDIS_PORT ENTRY_PORT \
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
  local marker="$1"
  "${PYTHON}" "${OWNED_HELPER}" list --marker "${marker}" |
    "${PYTHON}" -c 'import json,sys; print(",".join(str(x["pid"]) for x in json.load(sys.stdin)["processes"]))'
}

record_remote_pids() {
  local marker="$1"
  "${SSH[@]}" "${REMOTE_SSH}" \
    python3 "${OWNED_HELPER}" list --marker "${marker}" |
    "${PYTHON}" -c 'import json,sys; print(",".join(str(x["pid"]) for x in json.load(sys.stdin)["processes"]))'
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
  "${PYTHON}" - "${host}" "${timeout_s}" \
    "${RAY_PORT}" "${RAY_CLIENT_PORT}" "${NODE_MANAGER_PORT}" \
    "${OBJECT_MANAGER_PORT}" "${DASHBOARD_AGENT_PORT}" \
    "${DASHBOARD_AGENT_GRPC_PORT}" "${RUNTIME_ENV_AGENT_PORT}" \
    "${METRICS_PORT}" <<'PY'
import socket
import sys
import time

host = sys.argv[1]
deadline = time.monotonic() + float(sys.argv[2])
ports = [int(value) for value in sys.argv[3:]]
while True:
    listening = []
    for port in ports:
        with socket.socket() as sock:
            sock.settimeout(0.2)
            if sock.connect_ex((host, port)) == 0:
                listening.append(port)
    if not listening:
        raise SystemExit(0)
    if time.monotonic() >= deadline:
        print(
            f"Ray ports still listening on {host}: {listening}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    time.sleep(0.25)
PY
}

start_owned_redis() {
  local marker="${RUN_TAG}-redis"
  local log_path="${RUN_DIR}/logs/redis.log"
  setsid env OMNI_FLOW_PD_REDIS_MARKER="${marker}" \
    redis-server \
      --bind 127.0.0.1 "${RAY_HEAD_IP}" \
      --port "${REDIS_PORT}" \
      --protected-mode no \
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
    if redis-cli -h "${RAY_HEAD_IP}" -p "${REDIS_PORT}" ping \
        2>/dev/null | grep -Fxq PONG; then
      redis-cli -h "${RAY_HEAD_IP}" -p "${REDIS_PORT}" \
        set omni_flow_pd_owner "${RUN_TAG}" >/dev/null
    fi
    if [[ "$(redis-cli -h "${RAY_HEAD_IP}" -p "${REDIS_PORT}" \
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
  owner="$(redis-cli -h "${RAY_HEAD_IP}" -p "${REDIS_PORT}" \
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
    owner="$(redis-cli -h "${RAY_HEAD_IP}" -p "${REDIS_PORT}" \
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
  : "${OMNI_FLOW_MODEL_ROOT:?set OMNI_FLOW_MODEL_ROOT to the DeepSeek-V2 checkpoint directory}"
  set_topology "${TOPOLOGY_ARG}"
  set_topology_ports "${TOPOLOGY_ARG}"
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
    --python-overlay "${OMNI_FLOW_PD_PYTHON_OVERLAY}" \
    --remote-python "${OMNI_FLOW_PD_REMOTE_PYTHON_BIN:-python3}" \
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
  setsid env OMNI_FLOW_LOG_DIR="${RUN_DIR}/logs/roles/prefill" \
    OMNI_FLOW_PD_RAY_MARKER="${HEAD_RAY_MARKER}" \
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
    --include-dashboard=false \
    --disable-usage-stats \
    >"${RUN_DIR}/logs/ray_head_start.log" 2>&1
}

start_decode_ray() {
  "${SSH[@]}" "${REMOTE_SSH}" bash -s -- \
    "${PROJECT_ROOT}" "${RAY_HEAD_IP}" "${DECODE_NODE_IP}" "${RAY_PORT}" \
    "${RAY_CLIENT_PORT}" "${NODE_MANAGER_PORT}" "${OBJECT_MANAGER_PORT}" \
    "${DASHBOARD_AGENT_PORT}" "${DASHBOARD_AGENT_GRPC_PORT}" \
    "${RUNTIME_ENV_AGENT_PORT}" "${METRICS_PORT}" "${MIN_WORKER_PORT}" \
    "${MAX_WORKER_PORT}" "${OMNI_FLOW_PD_RAY_GPUS_PER_HOST}" \
    "${OMNI_FLOW_PD_RAY_CPUS_PER_HOST}" \
    "${OMNI_FLOW_PD_OBJECT_STORE_MEMORY_BYTES}" "${DECODE_RAY_MARKER}" \
    "${RUN_DIR}/logs/roles/decode" "${OMNI_FLOW_PD_PYTHON_OVERLAY}" \
    "${__OMNI_FLOW_USE_RUST_ZMQ_IPC_CLIENT__}" \
    "${__OMNI_FLOW_USE_RUST_ZMQ_IPC_SERVER__}" \
    "${OMNI_FLOW_PD_REMOTE_PYTHON_BIN:-python3}" \
    >"${RUN_DIR}/logs/ray_decode_start.log" 2>&1 <<'REMOTE'
set -euo pipefail
project_root="$1"; head_ip="$2"; node_ip="$3"; ray_port="$4"
client_port="$5"; node_port="$6"; object_port="$7"; agent_port="$8"
agent_grpc="$9"; shift 9
runtime_port="$1"; metrics_port="$2"; worker_min="$3"; worker_max="$4"
num_gpus="$5"; num_cpus="$6"; object_store_memory="$7"; marker="$8"
log_dir="$9"; python_overlay="${10}"; rust_client="${11}"; rust_server="${12}"
python_bin="${13}"
[[ -x "${python_bin}" ]] || { echo "remote Python is not executable: ${python_bin}" >&2; exit 2; }
export PATH="$(dirname "${python_bin}"):${PATH}"
# Pin create_env.sh to the interpreter explicitly passed by the orchestrator.
# Relying on PATH alone permits a pre-existing remote OMNI_FLOW_PYTHON_BIN to
# silently select another Python, so preflight can pass while Ray startup uses
# an environment without the ray package.
export OMNI_FLOW_PYTHON_BIN="${python_bin}"
# shellcheck disable=SC1090
source "${project_root}/omni_flow/deploy/create_env.sh" >/dev/null
if [[ -d "${python_overlay}" ]]; then
  export PYTHONPATH="${python_overlay}${PYTHONPATH:+:${PYTHONPATH}}"
fi
export PYTHONPATH="${project_root}:${PYTHONPATH}"
export __OMNI_FLOW_USE_RUST_ZMQ_IPC_CLIENT__="${rust_client}"
export __OMNI_FLOW_USE_RUST_ZMQ_IPC_SERVER__="${rust_server}"
setsid env OMNI_FLOW_LOG_DIR="${log_dir}" \
  OMNI_FLOW_PD_RAY_MARKER="${marker}" \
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
      --service-log "${RUN_DIR}/logs/service.log" \
      --redis-host "${RAY_HEAD_IP}" --redis-port "${REDIS_PORT}" \
      --entry-host "${RAY_HEAD_IP}" --entry-port "${ENTRY_PORT}" \
      --expected-role "llm=${OMNI_FLOW_DECODE_REPLICAS}" \
      --expected-role "llm_prefill=${OMNI_FLOW_PREFILL_REPLICAS}" \
      --timeout "${OMNI_FLOW_PD_READY_PROBE_TIMEOUT_S}" \
      --output "${output}" >/dev/null 2>&1; then
      echo "service lost role-level readiness during stability window" >&2
      return 1
    fi
    if [[ "${OMNI_FLOW_PD_USE_EXISTING_RAY}" != "1" ]]; then
      if [[ -z "$(record_pids "${HEAD_RAY_MARKER}")" \
            || -z "$(record_remote_pids "${DECODE_RAY_MARKER}")" ]]; then
        echo "run-owned Ray process disappeared during stability window" >&2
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
  export OMNI_FLOW_PREFILL_REPLICAS OMNI_FLOW_PREFILL_TP
  export OMNI_FLOW_DECODE_REPLICAS OMNI_FLOW_DECODE_TP
  export OMNI_FLOW_GP_NAMESPACE PREFILL_IB DECODE_IB
  export OMNI_FLOW_MODEL_ROOT ENTRY_PORT OMNI_FLOW_WATERMARK_ENABLED
  export PREFILL_MC_GID_INDEX DECODE_MC_GID_INDEX
  export OMNI_FLOW_TIMELINE_ENABLED=true
  export OMNI_FLOW_REQUEST_TIMELINE_ENABLED=true
  export OMNI_FLOW_LOG_DIR="${RUN_DIR}/logs/roles"
  export OMNI_FLOW_MM_RPC_DIAGNOSTICS=1
  export OMNI_FLOW_MM_RPC_SLOW_LOG=1
  export OMNI_FLOW_MM_RPC_SLOW_MS="${OMNI_FLOW_MM_RPC_SLOW_MS:-20}"
  export OMNI_FLOW_TRANSFER_DIAGNOSTICS="${OMNI_FLOW_TRANSFER_DIAGNOSTICS:-1}"
  # Ray normally collapses structurally similar actor stdout.  Transfer
  # diagnostics are one bounded record per physical batch; preserve every
  # record so percentile analysis is based on samples rather than a
  # "repeated Nx" summary line.  Keep a caller-provided allow regex intact.
  export RAY_DEDUP_LOGS_ALLOW_REGEX="${RAY_DEDUP_LOGS_ALLOW_REGEX:-\\[TRANSFER-DIAG\\]}"
  export OMNI_FLOW_ARCHITECTURES=DeepseekV2OmniTestForCausalLM
  export __OMNI_FLOW_USE_RUST_ZMQ_IPC_CLIENT__=0
  export __OMNI_FLOW_USE_RUST_ZMQ_IPC_SERVER__=0

  # Preserve Python's real argv[0].  Replacing it with ``exec -a`` makes the
  # relocatable Python 3.11 runtime infer /install as its prefix and prevents
  # even the stdlib ``encodings`` module from loading.  Ownership is carried
  # in /proc/<pid>/environ instead.
  setsid env OMNI_FLOW_PD_SERVICE_MARKER="${RUN_TAG}-service" \
    "${PYTHON}" -m omni_flow.deploy.launch.cli serve \
    --graph-config "${GRAPH_CONFIG}" \
    --resource-config "${RESOURCE_CONFIG}" \
    --config-path "${APP_CONFIG}" \
    --redis-host "${RAY_HEAD_IP}" --redis-port "${REDIS_PORT}" \
    --ray-address "${RAY_HEAD_IP}:${RAY_PORT}" \
    --wait-timeout 600 --no-daemon \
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
      --service-log "${RUN_DIR}/logs/service.log" \
      --redis-host "${RAY_HEAD_IP}" --redis-port "${REDIS_PORT}" \
      --entry-host "${RAY_HEAD_IP}" --entry-port "${ENTRY_PORT}" \
      --expected-role "llm=${OMNI_FLOW_DECODE_REPLICAS}" \
      --expected-role "llm_prefill=${OMNI_FLOW_PREFILL_REPLICAS}" \
      --timeout "${OMNI_FLOW_PD_READY_PROBE_TIMEOUT_S}" \
      --output "${readiness_output}" \
      >/dev/null 2>&1; then
      echo "service readiness gate passed: Entry healthy; llm and llm_prefill routable"
      run_service_stability_gate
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
  : "${OMNI_FLOW_MODEL_ROOT:?set OMNI_FLOW_MODEL_ROOT to the DeepSeek-V2 checkpoint directory}"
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
  REDIS_PID=""; REDIS_START_TICKS=""; SERVICE_PID=""; SERVICE_PGID=""; HEAD_RAY_PIDS=""; DECODE_RAY_PIDS=""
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
    "${SCRIPT_DIR}/pd_preflight.py" "${SERVICE_READINESS_HELPER}" \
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
  if ! launch_service; then
    RUN_STATUS="failed_service_start"; write_state
    stop_run
    return 1
  fi
  RUN_STATUS="running"
  write_state
  echo "run=${RUN_ID} topology=${TOPOLOGY_ARG} entry=http://${RAY_HEAD_IP}:${ENTRY_PORT}/request"
  echo "artifacts=${RUN_DIR}"
}

collect_logs() {
  mkdir -p "${RUN_DIR}/logs/ray_head" "${RUN_DIR}/logs/ray_decode"
  if [[ -d "${HEAD_RAY_MARKER}/session_latest/logs" ]]; then
    cp -a "${HEAD_RAY_MARKER}/session_latest/logs/." "${RUN_DIR}/logs/ray_head/" || true
  fi
  "${SSH[@]}" "${REMOTE_SSH}" \
    tar -C "${DECODE_RAY_MARKER}/session_latest" -cf - logs 2>/dev/null |
    tar -C "${RUN_DIR}/logs/ray_decode" --strip-components=1 -xf - 2>/dev/null || true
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
    --service-log "${RUN_DIR}/logs/service.log" \
    --redis-host "${RAY_HEAD_IP}" --redis-port "${REDIS_PORT}" \
    --entry-host "${RAY_HEAD_IP}" --entry-port "${ENTRY_PORT}" \
    --expected-role "llm=${OMNI_FLOW_DECODE_REPLICAS}" \
    --expected-role "llm_prefill=${OMNI_FLOW_PREFILL_REPLICAS}" \
    --timeout "${OMNI_FLOW_PD_READY_PROBE_TIMEOUT_S}" \
    --output "${RUN_DIR}/benchmark_readiness.json" >/dev/null 2>&1; then
    echo "benchmark refused: fresh service readiness failed" >&2
    return 2
  fi
  local output="${RUN_DIR}/benchmark.json"
  local failure_diagnostic="${RUN_DIR}/benchmark_failure.json"
  local service_log="${RUN_DIR}/logs/service.log"
  local service_log_offset=0
  if [[ -f "${service_log}" ]]; then
    service_log_offset="$(stat --format='%s' -- "${service_log}")"
  fi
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
  local benchmark_rc=0
  "${PYTHON}" "${SCRIPT_DIR}/benchmark_pd.py" \
    --url "http://${RAY_HEAD_IP}:${ENTRY_PORT}/request" \
    --requests "${OMNI_FLOW_PD_REQUESTS:-512}" \
    --concurrency "${OMNI_FLOW_PD_CONCURRENCY:-8}" \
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
      transfer_evidence_args=(--require-remote-copy)
      if [[ "${OMNI_FLOW_PREFILL_TP}" != "${OMNI_FLOW_DECODE_TP}" ]]; then
        transfer_evidence_args+=(--require-permute)
      fi
      ;;
    0|false|FALSE|no|NO|off|OFF)
      ;;
    *)
      echo "invalid OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE="\
"${OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE}; expected boolean" >&2
      analysis_rc=2
      ;;
  esac
  "${PYTHON}" "${SCRIPT_DIR}/analyze_pd_logs.py" "${RUN_DIR}" \
    --resource "${RUN_DIR}/$(basename "${RESOURCE_CONFIG}")" \
    --expected-strict-groups "${OMNI_FLOW_PD_EXPECTED_STRICT_GROUPS}" \
    --output "${RUN_DIR}/analysis.json" \
    --service-log-offset "${analysis_log_offset}" \
    "${transfer_evidence_args[@]}" || analysis_rc=$?
  if (( benchmark_rc != 0 )); then
    return "${benchmark_rc}"
  fi
  return "${analysis_rc}"
}

analyze_run() {
  load_state
  collect_logs
  "${PYTHON}" "${SCRIPT_DIR}/analyze_pd_logs.py" "${RUN_DIR}" \
    --resource "${RUN_DIR}/$(basename "${RESOURCE_CONFIG}")" \
    --expected-strict-groups "${OMNI_FLOW_PD_EXPECTED_STRICT_GROUPS}" \
    --output "${RUN_DIR}/analysis.json"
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
