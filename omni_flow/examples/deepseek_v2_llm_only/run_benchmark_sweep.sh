#!/bin/bash
# 单机单实例 sweep. 复用根目录 benchmark_client.py（完全一样的采样口径）。
# 用法:
#   bash run_benchmark_sweep.sh openai        # -> http://127.0.0.1:8181/v1/chat/completions
#   bash run_benchmark_sweep.sh sglang        # -> http://127.0.0.1:30000/generate
#   CONCURRENCIES="4 8 16" bash run_benchmark_sweep.sh sglang
#   NUM_REQUESTS=80 bash run_benchmark_sweep.sh openai
#   bash run_benchmark_sweep.sh openai --single     # 只跑 1 条被测请求 (warmup=5)
#                                                    # 配合 perf 打点分析单请求 timeline
#   REQUEST_TRACE=1 TRACE_PREFIX=debug bash run_benchmark_sweep.sh openai --single
#                                                    # 在 WebUI Request Timeline 查看原始 span
#   BENCHMARK_ID=rust-ipc-c16 RUNS=3 TRANSPORT_MODE=python \
#     bash run_benchmark_sweep.sh openai             # 严格 Python/Rust A/B 的 Python 组

set -uo pipefail

BACKEND="${1:-}"
if [[ "${BACKEND}" != "openai" && "${BACKEND}" != "sglang" ]]; then
  echo "usage: $0 {openai|sglang} [--single]" >&2
  exit 2
fi
shift

# 解析可选参数
SINGLE_MODE=0
KEEP_PERF=0
REQUEST_TRACE="${REQUEST_TRACE:-0}"
for arg in "$@"; do
  case "$arg" in
    --single)     SINGLE_MODE=1 ;;
    *)
      echo "unknown option: $arg" >&2
      echo "usage: $0 {openai|sglang} [--single]" >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_CLIENT="${SCRIPT_DIR}/benchmark_client.py"
if [[ ! -f "${BENCH_CLIENT}" ]]; then
  echo "cannot find benchmark_client.py at ${BENCH_CLIENT}" >&2
  exit 2
fi

if (( SINGLE_MODE == 1 )); then
  RESULT_DIR="${RESULT_DIR:-${SCRIPT_DIR}/results_perf_single}"
else
  RESULT_DIR="${RESULT_DIR:-${SCRIPT_DIR}/results}"
fi
mkdir -p "${RESULT_DIR}"

if [[ "${BACKEND}" == "openai" ]]; then
  URL="${URL:-http://127.0.0.1:8181/v1/chat/completions}"
else
  URL="${URL:-http://127.0.0.1:30000/generate}"
fi

if (( SINGLE_MODE == 1 )); then
  # 单请求模式: C=1, N=1 measured, warmup=5 避开 cuda graph/KV 冷启动
  CONCURRENCIES="${CONCURRENCIES:-1}"
  NUM_REQUESTS="${NUM_REQUESTS:-1}"
  WARMUP="${WARMUP:-5}"
  PREWARMUP="${PREWARMUP:-0}"
else
  CONCURRENCIES="${CONCURRENCIES:-8}"
  WARMUP="${WARMUP:-5}"
  PREWARMUP="${PREWARMUP:-8}"
fi
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
RUNS="${RUNS:-1}"
BENCHMARK_ID="${BENCHMARK_ID:-}"
SERVER_MANIFEST="${SERVER_MANIFEST:-}"

# TRANSPORT_MODE 只用于 Omni-Flow Python/Rust IPC A/B；常规 benchmark 保持 unspecified。
TRANSPORT_MODE="${TRANSPORT_MODE:-unspecified}"
ROUTER_MODE="${OMNI_FLOW_IPC_ROUTER_MODE:-unspecified}"
if [[ "${TRANSPORT_MODE}" != "unspecified" && "${TRANSPORT_MODE}" != "python" && "${TRANSPORT_MODE}" != "rust" ]]; then
  echo "TRANSPORT_MODE must be one of unspecified, python, rust" >&2
  exit 2
fi
if [[ "${ROUTER_MODE}" != "unspecified" && "${ROUTER_MODE}" != "python" && "${ROUTER_MODE}" != "rust" ]]; then
  echo "OMNI_FLOW_IPC_ROUTER_MODE must be one of unspecified, python, rust" >&2
  exit 2
fi
if [[ "${BACKEND}" != "openai" && ( "${TRANSPORT_MODE}" != "unspecified" || "${ROUTER_MODE}" != "unspecified" ) ]]; then
  echo "TRANSPORT_MODE and OMNI_FLOW_IPC_ROUTER_MODE are only valid for the local OpenAI service" >&2
  exit 2
fi
if [[ "${TRANSPORT_MODE}" != "unspecified" ]]; then
  if [[ -z "${BENCHMARK_ID}" || -z "${SERVER_MANIFEST}" ]]; then
    echo "strict transport A/B requires BENCHMARK_ID and SERVER_MANIFEST" >&2
    exit 2
  fi
  if [[ ! -f "${SERVER_MANIFEST}" ]]; then
    echo "server manifest does not exist: ${SERVER_MANIFEST}" >&2
    exit 2
  fi
fi
if ! [[ "${RUNS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "RUNS must be a positive integer" >&2
    exit 2
fi
if [[ "${REQUEST_TRACE}" != "0" && "${REQUEST_TRACE}" != "1" ]]; then
  echo "REQUEST_TRACE must be 0 or 1" >&2
  exit 2
fi
if [[ "${REQUEST_TRACE}" == "1" && "${BACKEND}" != "openai" ]]; then
  echo "REQUEST_TRACE is only supported for the local OpenAI service" >&2
  exit 2
fi



echo "==== sweep backend=${BACKEND} url=${URL} concurrencies='${CONCURRENCIES}' \
prewarmup=${PREWARMUP} warmup=${WARMUP} single=${SINGLE_MODE} runs=${RUNS} \
benchmark_id=${BENCHMARK_ID:-none} transport=${TRANSPORT_MODE} router=${ROUTER_MODE} \
"

for RUN_INDEX in $(seq 1 "${RUNS}"); do
  _first=1
  for C in ${CONCURRENCIES}; do
  if (( SINGLE_MODE == 1 )); then
    N="${NUM_REQUESTS}"
  else
    N_DEFAULT=$(( C * 16 ))
    if (( N_DEFAULT < 50 )); then N_DEFAULT=50; fi
    N="${NUM_REQUESTS:-${N_DEFAULT}}"
  fi

  if (( _first == 1 )); then
    PW="${PREWARMUP}"
    _first=0
  else
    PW=0
  fi

    if (( SINGLE_MODE == 1 )); then
      OUT="${RESULT_DIR}/${BACKEND}_single_c${C}_run${RUN_INDEX}.json"
    elif (( RUNS > 1 )) || [[ "${TRANSPORT_MODE}" != "unspecified" ]]; then
      OUT="${RESULT_DIR}/${BACKEND}_c${C}_run${RUN_INDEX}.json"
    else
      OUT="${RESULT_DIR}/${BACKEND}_c${C}.json"
    fi
    echo ""
    echo "==== [run=${RUN_INDEX} C=${C}] N=${N} max_new=${MAX_NEW_TOKENS} warmup=${WARMUP} prewarmup=${PW} -> ${OUT}"
    CLIENT_ARGS=(
      --backend "${BACKEND}"
      --url "${URL}"
      --concurrency "${C}"
      --num-requests "${N}"
      --max-new-tokens "${MAX_NEW_TOKENS}"
      --warmup "${WARMUP}"
      --prewarmup "${PW}"
      --benchmark-id "${BENCHMARK_ID}"
      --transport-mode "${TRANSPORT_MODE}"
      --router-mode "${ROUTER_MODE}"
      --run-index "${RUN_INDEX}"
      --output "${OUT}"
    )
    if [[ -n "${SERVER_MANIFEST}" ]]; then
      CLIENT_ARGS+=(--server-manifest "${SERVER_MANIFEST}")
    fi
    if [[ "${REQUEST_TRACE}" == "1" ]]; then
      CLIENT_ARGS+=(--request-trace)
    fi
    python "${BENCH_CLIENT}" "${CLIENT_ARGS[@]}" || \
      echo "[warn] run=${RUN_INDEX} C=${C} sweep exited non-zero, continuing"

    if (( SINGLE_MODE == 0 )); then
      sleep 5
    fi
  done
done

echo ""
echo "==== sweep done. results in ${RESULT_DIR}/"
if (( SINGLE_MODE == 1 )); then
  ls -1 "${RESULT_DIR}"/${BACKEND}_single_c*.json 2>/dev/null
else
  ls -1 "${RESULT_DIR}"/${BACKEND}_c*.json 2>/dev/null
fi
