#!/bin/bash
# sglang 官方 disaggregation 1P1D 两机版.
#
# 拓扑:
#   PREFILL_HOST (机器 A, cuda:0)  http://${PREFILL_HOST}:30000  bootstrap 8998
#   DECODE_HOST  (机器 B, cuda:0)  http://${DECODE_HOST}:30001
#   LB_HOST      (通常 = PREFILL_HOST, 也可独立机器)  http://${LB_HOST}:8188
#
# 参数与单机版 start_sglang_1p1d.sh 对齐 (COMMON_ARGS 完全一致), 只是把 prefill / decode
# 拆到两台机器上, 并显式暴露 --host 0.0.0.0 让对端可访问 bootstrap 端口.
#
# 使用流程:
#   # 在两台机器上都 export
#   export MODEL_PATH=/path/to/DeepSeek-V2-Lite
#   # RDMA NIC 自动探测，可选用 OMNI_FLOW_IB_DEVICE 覆盖
#   export PREFILL_HOST=10.10.10.10            # 机器 A IP
#   export DECODE_HOST=10.238.31.192           # 机器 B IP
#   export LB_HOST=${PREFILL_HOST}             # 默认与 prefill 同机
#
#   # 分角色启动 (每台机器上执行对应的一条)
#   bash start_sglang_1p1d_2node.sh prefill    # 机器 A
#   bash start_sglang_1p1d_2node.sh decode     # 机器 B
#   bash start_sglang_1p1d_2node.sh lb         # 机器 A (或 LB_HOST 所在机)
#
#   # 停止 (每台机器上执行对应角色)
#   bash start_sglang_1p1d_2node.sh --stop prefill
#   bash start_sglang_1p1d_2node.sh --stop decode
#   bash start_sglang_1p1d_2node.sh --stop lb
#   bash start_sglang_1p1d_2node.sh --stop all   # 一次清本机所有 sglang 进程

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${SCRIPT_DIR}/logs"
PID_DIR="${SCRIPT_DIR}/logs/pids"
mkdir -p "${LOG_DIR}" "${PID_DIR}"

MODEL_PATH="${MODEL_PATH:-${OMNI_FLOW_MODEL_ROOT:-}}"
IB_DEVICE=""
if [[ "${1:-}" == "prefill" || "${1:-}" == "decode" ]]; then
  IB_DEVICE="$("${OMNI_FLOW_PYTHON_BIN:-python3}" "${SCRIPT_DIR}/ib_device.py")" || exit 1
fi

PREFILL_HOST="${PREFILL_HOST:-}"
DECODE_HOST="${DECODE_HOST:-}"
LB_HOST="${LB_HOST:-${PREFILL_HOST}}"

PREFILL_PORT="${PREFILL_PORT:-30000}"
DECODE_PORT="${DECODE_PORT:-30001}"
BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-8998}"
LB_PORT="${LB_PORT:-8188}"

CUDA_ID="${CUDA_ID:-0}"

COMMON_ARGS=(
  --model-path "${MODEL_PATH}"
  --trust-remote-code
  --tp 1
  --dp-size 1
  --ep-size 1
  --page-size 64
  --mem-fraction-static 0.75
  --max-running-requests 16
  --max-prefill-tokens 999999
  --chunked-prefill-size 512
  --schedule-conservativeness 5
  --cuda-graph-max-bs 16
  --disable-overlap-schedule
  --disable-piecewise-cuda-graph
  --enable-metrics
  --attention-backend triton
  --load-balance-method round_robin
  --decode-log-interval 50
  --watchdog-timeout 9999999
  --disaggregation-transfer-backend mooncake
  --disaggregation-ib-device "${IB_DEVICE}"
  --host 0.0.0.0
  --log-level info
)

do_stop() {
  local target="$1"
  case "${target}" in
    prefill|decode|lb|mini_lb)
      local name="${target}"
      [[ "${name}" == "lb" ]] && name="mini_lb"
      pid_file="${PID_DIR}/${name}.pid"
      if [[ -f "${pid_file}" ]]; then
        pid=$(cat "${pid_file}")
        if kill -0 "${pid}" 2>/dev/null; then
          echo "[stop] killing ${name} pid=${pid}"
          kill "${pid}" 2>/dev/null
        fi
        rm -f "${pid_file}"
      fi
      ;;
    all)
      for n in prefill decode mini_lb; do
        do_stop "${n}"
      done
      pkill -f "sglang.launch_server.*port ${PREFILL_PORT}" 2>/dev/null
      pkill -f "sglang.launch_server.*port ${DECODE_PORT}" 2>/dev/null
      pkill -f "sglang_router.launch_router" 2>/dev/null
      ;;
    *)
      echo "[stop] 未知 target: ${target}" >&2
      exit 1
      ;;
  esac
  echo "[stop] ${target} done"
}

require_env() {
  for k in "$@"; do
    if [[ -z "${!k:-}" ]]; then
      echo "[error] 需要 export ${k}=<value>" >&2
      exit 1
    fi
  done
}

if [[ "${1:-}" == "--stop" ]]; then
  do_stop "${2:-all}"
  exit 0
fi

ROLE="${1:-}"
if [[ -z "${ROLE}" ]]; then
  echo "用法: $0 {prefill|decode|lb} | --stop {prefill|decode|lb|all}" >&2
  exit 1
fi

echo "==== [sglang-2node] ROLE=${ROLE}"
echo "==== [sglang-2node] MODEL_PATH=${MODEL_PATH}"
echo "==== [sglang-2node] IB_DEVICE=${IB_DEVICE}"
echo "==== [sglang-2node] PREFILL=${PREFILL_HOST}:${PREFILL_PORT} (bootstrap ${BOOTSTRAP_PORT})"
echo "==== [sglang-2node] DECODE =${DECODE_HOST}:${DECODE_PORT}"
echo "==== [sglang-2node] LB     =${LB_HOST}:${LB_PORT}"

case "${ROLE}" in
  prefill)
    require_env MODEL_PATH
    CUDA_VISIBLE_DEVICES="${CUDA_ID}" python -m sglang.launch_server \
      "${COMMON_ARGS[@]}" \
      --port "${PREFILL_PORT}" \
      --disaggregation-mode prefill \
      --disaggregation-bootstrap-port "${BOOTSTRAP_PORT}" \
      > "${LOG_DIR}/sglang_prefill.log" 2>&1 &
    echo $! > "${PID_DIR}/prefill.pid"
    echo "[start] prefill pid=$(cat ${PID_DIR}/prefill.pid) (cuda:${CUDA_ID})"
    echo "[start] tail -f ${LOG_DIR}/sglang_prefill.log"
    wait
    ;;

  decode)
    require_env MODEL_PATH
    CUDA_VISIBLE_DEVICES="${CUDA_ID}" python -m sglang.launch_server \
      "${COMMON_ARGS[@]}" \
      --port "${DECODE_PORT}" \
      --disaggregation-mode decode \
      > "${LOG_DIR}/sglang_decode.log" 2>&1 &
    echo $! > "${PID_DIR}/decode.pid"
    echo "[start] decode pid=$(cat ${PID_DIR}/decode.pid) (cuda:${CUDA_ID})"
    echo "[start] tail -f ${LOG_DIR}/sglang_decode.log"
    wait
    ;;

  lb|mini_lb)
    require_env PREFILL_HOST DECODE_HOST
    python -m sglang_router.launch_router \
      --mini-lb \
      --pd-disaggregation \
      --prefill "http://${PREFILL_HOST}:${PREFILL_PORT}" "${BOOTSTRAP_PORT}" \
      --decode  "http://${DECODE_HOST}:${DECODE_PORT}" \
      --host 0.0.0.0 --port "${LB_PORT}" \
      > "${LOG_DIR}/sglang_lb.log" 2>&1 &
    echo $! > "${PID_DIR}/mini_lb.pid"
    echo "[start] mini_lb pid=$(cat ${PID_DIR}/mini_lb.pid)"
    echo "[start] mini_lb listening on 0.0.0.0:${LB_PORT}"
    echo "[start] tail -f ${LOG_DIR}/sglang_lb.log"
    wait
    ;;

  *)
    echo "未知 ROLE: ${ROLE}" >&2
    echo "用法: $0 {prefill|decode|lb} | --stop {prefill|decode|lb|all}" >&2
    exit 1
    ;;
esac
