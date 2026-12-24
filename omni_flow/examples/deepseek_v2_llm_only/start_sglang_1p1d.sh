#!/bin/bash
# sglang 官方 disaggregation 1P1D (单机双卡).
# 拓扑:
#   cuda:0 = prefill server   http://127.0.0.1:30000  bootstrap 8998
#   cuda:1 = decode  server   http://127.0.0.1:30001
#   mini_lb                   http://127.0.0.1:8188
#
# 用法:
#   MODEL_PATH=/path/to/DeepSeek-V2-Lite bash start_sglang_1p1d.sh          # 前台启动 (3 进程)
#   bash start_sglang_1p1d.sh --stop                                       # 停掉 3 进程
#
# 前置: pip install sglang, mooncake 环境已就绪 (与 omni-flow 共用 RDMA 环境即可).

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${SCRIPT_DIR}/logs"
PID_DIR="${SCRIPT_DIR}/logs/pids"
mkdir -p "${LOG_DIR}" "${PID_DIR}"

MODEL_PATH="${MODEL_PATH:-${OMNI_FLOW_MODEL_ROOT}}"
IB_DEVICE=""
if [[ "${1:-}" != "--stop" ]]; then
  IB_DEVICE="$("${OMNI_FLOW_PYTHON_BIN:-python3}" "${SCRIPT_DIR}/ib_device.py")" || exit 1
fi
PREFILL_PORT="${PREFILL_PORT:-30000}"
DECODE_PORT="${DECODE_PORT:-30001}"
BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-8998}"
LB_PORT="${LB_PORT:-8188}"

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
  for name in prefill decode mini_lb; do
    pid_file="${PID_DIR}/${name}.pid"
    if [[ -f "${pid_file}" ]]; then
      pid=$(cat "${pid_file}")
      if kill -0 "${pid}" 2>/dev/null; then
        echo "[stop] killing ${name} pid=${pid}"
        kill "${pid}" 2>/dev/null
      fi
      rm -f "${pid_file}"
    fi
  done
  # 兜底
  pkill -f "sglang.launch_server.*port ${PREFILL_PORT}" 2>/dev/null
  pkill -f "sglang.launch_server.*port ${DECODE_PORT}" 2>/dev/null
  pkill -f "sglang_router.launch_router" 2>/dev/null
  echo "[stop] done"
}

if [[ "${1:-}" == "--stop" ]]; then
  do_stop
  exit 0
fi

echo "==== [sglang] MODEL_PATH=${MODEL_PATH}"
echo "==== [sglang] IB_DEVICE=${IB_DEVICE}"
echo "==== [sglang] prefill=127.0.0.1:${PREFILL_PORT}  decode=127.0.0.1:${DECODE_PORT}  lb=127.0.0.1:${LB_PORT}"

# prefill (cuda:0)
CUDA_VISIBLE_DEVICES=0 python -m sglang.launch_server \
  "${COMMON_ARGS[@]}" \
  --port "${PREFILL_PORT}" \
  --disaggregation-mode prefill \
  --disaggregation-bootstrap-port "${BOOTSTRAP_PORT}" \
  > "${LOG_DIR}/sglang_prefill.log" 2>&1 &
echo $! > "${PID_DIR}/prefill.pid"
echo "[start] prefill pid=$(cat ${PID_DIR}/prefill.pid)"

# decode (cuda:1)
CUDA_VISIBLE_DEVICES=1 python -m sglang.launch_server \
  "${COMMON_ARGS[@]}" \
  --port "${DECODE_PORT}" \
  --disaggregation-mode decode \
  > "${LOG_DIR}/sglang_decode.log" 2>&1 &
echo $! > "${PID_DIR}/decode.pid"
echo "[start] decode pid=$(cat ${PID_DIR}/decode.pid)"

# 等两个 server ready (先粗粒度 sleep, 生产上应轮询 /health)
echo "[start] waiting 60s for prefill/decode ready..."
sleep 60

# mini_lb (新版 sglang-router: 无独立 mini_lb 入口, 通过 launch_router --mini-lb 走)
python -m sglang_router.launch_router \
  --mini-lb \
  --pd-disaggregation \
  --prefill "http://127.0.0.1:${PREFILL_PORT}" "${BOOTSTRAP_PORT}" \
  --decode "http://127.0.0.1:${DECODE_PORT}" \
  --host 0.0.0.0 --port "${LB_PORT}" \
  > "${LOG_DIR}/sglang_lb.log" 2>&1 &
echo $! > "${PID_DIR}/mini_lb.pid"
echo "[start] mini_lb pid=$(cat ${PID_DIR}/mini_lb.pid)"

echo "[start] all up. logs in ${LOG_DIR}/"
echo "[start] tail -f ${LOG_DIR}/sglang_prefill.log to watch."
echo "[start] run: bash $0 --stop  to teardown."
wait
