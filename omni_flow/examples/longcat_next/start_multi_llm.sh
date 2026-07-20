#!/bin/bash
# ==============================================================================
# LongcatNext 多 LLM 实例启动入口（llm_text / llm_img / llm_aud 共享权重）
#
# 说明
# ----
# 三个 LLM 实例均 TP=4，通过 layer co-locate 共享同一组 4 张物理卡：
#   llm_text（layer 0，owner）  → 写入模型权重到 IPC 共享显存
#   llm_img （layer 1，follower）→ 复用同一份权重，load_weights 为 no-op
#   llm_aud （layer 2，follower）→ 复用同一份权重，load_weights 为 no-op
# 三者各自维护独立的 KV cache，通过 Redis 屏障（KvPoolBarrier）对齐完成
# 权重加载后再评估剩余显存，避免 KV pool 超分。
# 显存占用：~4卡×50G（权重） + 3份各自独立的 KV cache。
#
# 用法（从项目根目录执行）：
#   bash omni_flow/examples/longcat_next/start_multi_llm.sh              # 单机 daemon
#   bash omni_flow/examples/longcat_next/start_multi_llm.sh --foreground # 前台调试
#   bash omni_flow/examples/longcat_next/start_multi_llm.sh --ray-address 192.168.1.1:6380
#   bash omni_flow/examples/longcat_next/start_multi_llm.sh --stop
#   bash omni_flow/examples/longcat_next/start_multi_llm.sh --status
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

GRAPH_CONFIG="omni_flow/examples/longcat_next/graph_multi_llm.py"
RESOURCE_CONFIG="omni_flow/examples/longcat_next/resource_multi_llm.yaml"
CONFIG_PATH="omni_flow/examples/longcat_next/config_sglang_multi_llm.yaml"

# longcat 专属 venv 固定在项目根下的 .venv-longcat（与 create_env_longcat.sh 保持一致）
export OMNI_FLOW_LONGCAT_ENV="${PROJECT_ROOT}/.venv-longcat"
#模型根目录（外部可覆盖）
export OMNI_FLOW_LONGCATNEXT_MODEL_ROOT="${OMNI_FLOW_LONGCATNEXT_MODEL_ROOT:-${PROJECT_ROOT}/longcat-next}"

echo "==== 初始化 Python 环境 ===="
if [ "${OMNI_FLOW_USE_FLUENTLLM:-0}" = "1" ]; then
    echo "==== 使用 FluentLLM 环境 ===="
    source omni_flow/deploy/create_env_fluentllm.sh
else
    echo "==== 使用 SGLang 环境 ===="
    source omni_flow/deploy/create_env.sh
fi
export OMNI_FLOW_LOG_GENERATE_PROMPT=1
# 防止 PyTorch caching allocator 在 manager 进程上把大段切碎导致 owner alloc OOM。
# 不用 expandable_segments:True —— 它走 VMM API 分配的显存与 CUDA IPC
# (cudaIpcGetMemHandle) 不兼容，manager 进程 reduce_tensor 会直接 raise
# "CUDA driver error: invalid argument"。
# max_split_size_mb:256 让 ≥256 MiB 的段不再被切，保留连续大段给 expert
# w13_weight (768 MiB) / w2_weight (384 MiB) 这种大块 owner alloc。和 IPC 完全兼容。
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:256"
LOG_FILE="${LOG_FILE:-omni_flow/examples/longcat_next/omni_flow_multi_llm.log}"
echo "==== 日志文件 ===="
echo "${LOG_FILE}"

export OMNI_FLOW_SHM_PREFIX="${OMNI_FLOW_SHM_PREFIX:-/dev/shm/omni_flow_${USER}}"
mkdir -p "${OMNI_FLOW_SHM_PREFIX}"

export OMNI_FLOW_LOG_DIR="${OMNI_FLOW_LOG_DIR:-${HOME}/.omni-flow/log}"
export OMNI_FLOW_WORKER_READY_TIMEOUT="${OMNI_FLOW_WORKER_READY_TIMEOUT:-1800}"

exec bash omni_flow/deploy/launch/start.sh \
    --graph-config    "${GRAPH_CONFIG}"  \
    --resource-config "${RESOURCE_CONFIG}" \
    --config-path     "${CONFIG_PATH}" \
    --resource-group  decode_group \
    --redis-host      127.0.0.1 \
    --redis-port      6379 \
    --foreground \
    "$@" > "${LOG_FILE}" 2>&1
