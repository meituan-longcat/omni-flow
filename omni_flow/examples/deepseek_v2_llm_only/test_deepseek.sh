#!/bin/bash
set -euo pipefail

export OMNI_FLOW_MODEL_ROOT=/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/DeepSeek-V2-Lite

MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_ROOT}"

START_SCRIPT=start.sh
RESULT_LOG=request_concurrent_multi_round1.log
WARMUP="${WARMUP:-8}"

cleanup() {
    bash "${START_SCRIPT}" --stop >/dev/null 2>&1 || true
}

# 测试脚本需要启动后继续发送请求，因此显式使用 daemon。
cleanup
bash "${START_SCRIPT}"

# 模型加载和 CUDA Graph 初始化耗时较长，等待 Entry HTTP 端口真正可用。
for ((i = 0; i < 600; i++)); do
    if (echo > /dev/tcp/127.0.0.1/8181) >/dev/null 2>&1; then
        break
    fi
    sleep 1
done
if ! (echo > /dev/tcp/127.0.0.1/8181) >/dev/null 2>&1; then
    echo "DeepSeek entry did not become ready on 127.0.0.1:8181 within 600s" >&2
    exit 1
fi

SESSIONS=64
CONCURRENCY=16
ROUNDS=2
MODE=multi

python request_concurrent.py \
    --mode "${MODE}" --sessions "${SESSIONS}" --concurrency "${CONCURRENCY}" --rounds "${ROUNDS}" \
    --warmup "${WARMUP}" --max-new-tokens "${MAX_NEW_TOKENS}" \
    > "${RESULT_LOG}" 2>&1

cat "${RESULT_LOG}"
grep -q "sessions: total=${SESSIONS} ok=${SESSIONS} failed=0" "${RESULT_LOG}"
EXPECTED_ROUNDS=$((SESSIONS * ROUNDS))
grep -q "rounds:   total=${EXPECTED_ROUNDS} ok=${EXPECTED_ROUNDS} failed=0" "${RESULT_LOG}"
