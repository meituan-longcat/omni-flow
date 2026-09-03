#!/bin/bash
set -euo pipefail

: "${OMNI_FLOW_MODEL_ROOT:?set OMNI_FLOW_MODEL_ROOT to the DeepSeek-V2 checkpoint directory}"
export OMNI_FLOW_MODEL_ROOT

# FUNCTION_TRACE=1 在 16 并发负载中仅追踪一个目标请求，输出 Perfetto JSON。
if [[ "${FUNCTION_TRACE:-0}" == "1" ]]; then
    export OMNI_FLOW_FUNCTION_TRACE=on
    export OMNI_FLOW_FUNCTION_TRACE_ID="${OMNI_FLOW_FUNCTION_TRACE_ID:-ft-$(date +%s)}"
    export OMNI_FLOW_FUNCTION_TRACE_DIR="${OMNI_FLOW_FUNCTION_TRACE_DIR:-${PWD}/function_traces}"
    # sys.setprofile 会放大逐 token Python 调用开销；函数链路分析无需生成完整 512 tokens。
    MAX_NEW_TOKENS="${TRACE_MAX_NEW_TOKENS:-8}"
else
    MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
fi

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

if [[ "${FUNCTION_TRACE:-0}" == "1" ]]; then
    SESSIONS="${TRACE_SESSIONS:-16}"
    CONCURRENCY="${TRACE_CONCURRENCY:-16}"
    ROUNDS=1
    MODE=single
    TRACE_SESSION_INDEX="${TRACE_SESSION_INDEX:-0}"
else
    SESSIONS=64
    CONCURRENCY=16
    ROUNDS=2
    MODE=multi
    TRACE_SESSION_INDEX=0
fi

python request_concurrent.py \
    --mode "${MODE}" --sessions "${SESSIONS}" --concurrency "${CONCURRENCY}" --rounds "${ROUNDS}" \
    --warmup "${WARMUP}" --max-new-tokens "${MAX_NEW_TOKENS}" \
    --trace-session-index "${TRACE_SESSION_INDEX}" \
    > "${RESULT_LOG}" 2>&1

cat "${RESULT_LOG}"
grep -q "sessions: total=${SESSIONS} ok=${SESSIONS} failed=0" "${RESULT_LOG}"
EXPECTED_ROUNDS=$((SESSIONS * ROUNDS))
grep -q "rounds:   total=${EXPECTED_ROUNDS} ok=${EXPECTED_ROUNDS} failed=0" "${RESULT_LOG}"

if [[ "${FUNCTION_TRACE:-0}" == "1" ]]; then
    # 给各进程最后一帧快照预留极短落盘时间，再合并 Entry/LLM/Memory Manager 轨道。
    sleep 1
    FUNCTION_TRACE_OUTPUT="${PROJECT_ROOT}/function_trace_${OMNI_FLOW_FUNCTION_TRACE_ID}.json"
    python -m omni_flow.control_flow.function_tracing \
        --merge "${OMNI_FLOW_FUNCTION_TRACE_DIR}" \
        --trace-id "${OMNI_FLOW_FUNCTION_TRACE_ID}" \
        --output "${FUNCTION_TRACE_OUTPUT}"
    echo "Function trace: ${FUNCTION_TRACE_OUTPUT}"
fi
