#!/bin/bash
# 扫并发 1/2/4/8/16/32, 分别落到 results/<backend>_c<C>.json.
# 用法:
#   bash run_sweep.sh omniflow                       # omni-flow /request
#   bash run_sweep.sh sglang                         # sglang mini_lb /generate
#   CONCURRENCIES="4 8 16" bash run_sweep.sh omniflow
#   NUM_REQUESTS=80 bash run_sweep.sh sglang

set -uo pipefail

BACKEND="${1:-}"
if [[ "${BACKEND}" != "omniflow" && "${BACKEND}" != "sglang" ]]; then
  echo "usage: $0 {omniflow|sglang}" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULT_DIR="${SCRIPT_DIR}/results"
mkdir -p "${RESULT_DIR}"

if [[ "${BACKEND}" == "omniflow" ]]; then
  URL="${URL:-http://127.0.0.1:8181/request}"
else
  URL="${URL:-http://127.0.0.1:8188/generate}"
fi

CONCURRENCIES="${CONCURRENCIES:-1 2 4 8 16}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
WARMUP="${WARMUP:-5}"
# 首档并发触发的 prewarmup 请求数 (仅用于 sweep 开始时一次性预热服务端 cuda graph/
# KV cache/传输通路); 后续并发档不再重复 prewarmup. 设 0 完全禁用.
PREWARMUP="${PREWARMUP:-8}"

echo "==== sweep backend=${BACKEND} url=${URL} concurrencies='${CONCURRENCIES}' prewarmup=${PREWARMUP} (first C only)"

_first=1
for C in ${CONCURRENCIES}; do
  # N = max(50, 4*C), 保证每档统计样本足够
  N_DEFAULT=$(( C * 4 ))
  if (( N_DEFAULT < 50 )); then N_DEFAULT=50; fi
  N="${NUM_REQUESTS:-${N_DEFAULT}}"

  if (( _first == 1 )); then
    PW="${PREWARMUP}"
    _first=0
  else
    PW=0
  fi

  OUT="${RESULT_DIR}/${BACKEND}_c${C}.json"
  echo ""
  echo "==== [C=${C}] N=${N} max_new=${MAX_NEW_TOKENS} prewarmup=${PW} -> ${OUT}"
  python "${SCRIPT_DIR}/bench_client.py" \
    --backend "${BACKEND}" \
    --url "${URL}" \
    --concurrency "${C}" \
    --num-requests "${N}" \
    --max-new-tokens "${MAX_NEW_TOKENS}" \
    --warmup "${WARMUP}" \
    --prewarmup "${PW}" \
    --output "${OUT}" || echo "[warn] C=${C} sweep exited non-zero, continuing"

  # 每档之间小停,让 server 排空
  sleep 5
done

echo ""
echo "==== sweep done. results in ${RESULT_DIR}/"
ls -1 "${RESULT_DIR}"/${BACKEND}_c*.json 2>/dev/null
