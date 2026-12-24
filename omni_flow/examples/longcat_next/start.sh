#!/bin/bash
# ==============================================================================
# LongcatNext 启动入口（LLM + 视觉/音频 encoder + 图像/音频 decoder + entry）
#
# 用法（从项目根目录执行）：
#   bash omni_flow/examples/longcat_next/start.sh              # 单机 daemon
#   bash omni_flow/examples/longcat_next/start.sh --foreground # 前台调试
#   bash omni_flow/examples/longcat_next/start.sh --ray-address 192.168.1.1:6380
#   bash omni_flow/examples/longcat_next/start.sh --stop
#   bash omni_flow/examples/longcat_next/start.sh --status
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

GRAPH_CONFIG="omni_flow/examples/longcat_next/graph.py"
RESOURCE_CONFIG="omni_flow/examples/longcat_next/resource.yaml"
CONFIG_PATH="omni_flow/examples/longcat_next/config_sglang.yaml"

# 模型根目录（外部可覆盖）
export OMNI_FLOW_LONGCATNEXT_MODEL_ROOT="${OMNI_FLOW_LONGCATNEXT_MODEL_ROOT:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/3A/multimodal/lichengjiang/debug_model_moe/hf_weight_dev/mm_lite-20260320-125433}"
export OMNI_FLOW_LONGCAT_OUTPUT_DIR="${OMNI_FLOW_LONGCAT_OUTPUT_DIR:-${SCRIPT_DIR}/output}"
mkdir -p "${OMNI_FLOW_LONGCAT_OUTPUT_DIR}"

# Image/audio decoders can be locally idle while the LLM is still generating
# the final multimodal token stream.  Keep their lightweight remote graph
# contexts alive through the request deadline instead of retiring them at the
# control-flow default of 30 seconds.  Temporary MM buffers are still released
# at each genuine idle boundary.
export __OMNI_FLOW_REMOTE_CONTEXT_IDLE_TTL_SEC__="${OMNI_FLOW_LONGCAT_REMOTE_CONTEXT_IDLE_TTL_SEC:-1800}"

echo "==== 初始化 Python 环境 ===="
if [ "${OMNI_FLOW_USE_FLUENTLLM:-0}" = "1" ]; then
    echo "==== 使用 FluentLLM 环境 ===="
    CONFIG_PATH="omni_flow/examples/longcat_next/config.yaml"
    source omni_flow/deploy/create_env_fluentllm.sh
else
    echo "==== 使用 SGLang 环境 ===="
    source omni_flow/deploy/create_env.sh
fi
export OMNI_FLOW_LOG_GENERATE_PROMPT=1

LOG_FILE="${LOG_FILE:-omni_flow/examples/longcat_next/omni_flow.log}"
echo "==== 日志文件 ===="
echo "${LOG_FILE}"

export OMNI_FLOW_SHM_PREFIX="${OMNI_FLOW_SHM_PREFIX:-/dev/shm/omni_flow_${USER}}"
mkdir -p "${OMNI_FLOW_SHM_PREFIX}"

export OMNI_FLOW_LOG_DIR="${OMNI_FLOW_LOG_DIR:-${HOME}/.omni-flow/log}"
# Ray 会在 RAY_TMPDIR 下创建自己的 ``ray/`` 子目录。按用户隔离可避免
# /tmp/ray/session_latest 被同机其他账号覆盖后误连、或事件日志无权限写入。
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/omni-flow-ray-${USER}}"
mkdir -p "${RAY_TMPDIR}"
# worker-ready 等待超时已挪进 resource.yaml 的 resources.ray.worker_ready_timeout_seconds。

exec bash omni_flow/deploy/launch/start.sh \
    --graph-config    "${GRAPH_CONFIG}"  \
    --resource-config "${RESOURCE_CONFIG}" \
    --config-path     "${CONFIG_PATH}" \
    --resource-group  decode_group \
    --redis-host      "${REDIS_HOST:-127.0.0.1}" \
    --redis-port      "${REDIS_PORT:-6379}" \
    --foreground \
    "$@" > "${LOG_FILE}" 2>&1
