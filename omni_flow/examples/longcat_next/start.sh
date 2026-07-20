#!/bin/bash
# ==============================================================================
# LongcatNext 启动入口（阶段 1：llm + entry，纯文本拓扑）
#
# 阶段说明
# ----
# 阶段 1：仅 llm + entry，纯文本处理，验证拓扑跑通
# 阶段 2：叠加 vision_encoder（接 longcat 视觉塔真权重）
# 阶段 3：叠加 audio_encoder（接 longcat 音频塔真权重）
# 阶段 4：叠加 postprocess（detokenize + 多模生成 decode）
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

# longcat 专属 venv 固定在项目根下的 .venv-longcat（与 create_env_longcat.sh 保持一致）
export OMNI_FLOW_LONGCAT_ENV="${PROJECT_ROOT}/.venv-longcat"

# 模型根目录（外部可覆盖）
export OMNI_FLOW_LONGCATNEXT_MODEL_ROOT="${OMNI_FLOW_LONGCATNEXT_MODEL_ROOT:-${PROJECT_ROOT}/longcat-next}"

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
