#!/bin/bash
# ==============================================================================
# DeepSeek-V2 LLM Only 启动入口
#
# 本脚本是对通用启动脚本的薄包装，预置了 DeepSeek-V2 的 graph/resource 配置路径。
# 所有参数透传给通用脚本，支持全部通用选项（--ray-address、--foreground 等）。
#
# 用法（从项目根目录执行）：
#   bash omni_flow/examples/deepseek_v2_llm_only/start.sh              # 单机 daemon
#   bash omni_flow/examples/deepseek_v2_llm_only/start.sh --foreground # 前台调试
#   bash omni_flow/examples/deepseek_v2_llm_only/start.sh --ray-address 192.168.1.1:6380
#   bash omni_flow/examples/deepseek_v2_llm_only/start.sh --stop
#   bash omni_flow/examples/deepseek_v2_llm_only/start.sh --status
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

export OMNI_FLOW_PYTHON_BIN="${OMNI_FLOW_PYTHON_BIN:-${OMNI_CI_PYTHON:-}}"
export OMNI_FLOW_MODEL_ROOT="${OMNI_FLOW_MODEL_ROOT:-/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/DeepSeek-V2-Lite}"

RESOURCE_CONFIG="${RESOURCE_CONFIG:-omni_flow/examples/deepseek_v2_llm_only/resource.yaml}"
_PROJ_ROOT="${PROJECT_ROOT}"
source "${PROJECT_ROOT}/omni_flow/deploy/llm_runtime_paths.sh" || exit 1

# ==============================================================================
# 1. 激活 Python 环境（所有子命令都需要，放在最前面）
# ==============================================================================
echo "==== 初始化 Python 环境 ===="
if [ "${OMNI_FLOW_USE_FLUENTLLM:-0}" = "1" ]; then
    echo "==== 使用 FluentLLM 环境 ===="
    GRAPH_CONFIG="${GRAPH_CONFIG:-omni_flow/examples/deepseek_v2_llm_only/graph.py}"
    CONFIG_PATH="${CONFIG_PATH:-omni_flow/examples/deepseek_v2_llm_only/config_fluentllm.yaml}"
else
    echo "==== 使用 ${OMNI_FLOW_LLM_ENGINE:-sglang} 环境 ===="
    GRAPH_CONFIG="${GRAPH_CONFIG:-omni_flow/examples/deepseek_v2_llm_only/graph_simple.py}"
    CONFIG_PATH="${CONFIG_PATH:-omni_flow/examples/deepseek_v2_llm_only/config_simple.yaml}"
fi
LOG_FILE="${LOG_FILE:-omni_flow/examples/deepseek_v2_llm_only/omni_flow.log}"
echo "==== 日志文件 ===="
echo "${LOG_FILE}"

export OMNI_FLOW_SHM_PREFIX="${OMNI_FLOW_SHM_PREFIX:-/dev/shm/omni_flow_${USER}}"
echo "==== 共享内存前缀: ${OMNI_FLOW_SHM_PREFIX} ===="

# 默认由 resource.yaml 根据有效 cpuset、NUMA 与 GPU 拓扑自动划分。
# 设置任一变量可仅覆盖对应模块；留空则使用自动规划结果。
export OMNI_FLOW_LLM_CPU_AFFINITY="${OMNI_FLOW_LLM_CPU_AFFINITY:-}"
export OMNI_FLOW_MM_CPU_AFFINITY="${OMNI_FLOW_MM_CPU_AFFINITY:-}"
export OMNI_FLOW_ENTRY_CPU_AFFINITY="${OMNI_FLOW_ENTRY_CPU_AFFINITY:-}"
export OMNI_FLOW_LLM_OMP_NUM_THREADS="${OMNI_FLOW_LLM_OMP_NUM_THREADS:-}"
echo "==== CPU affinity: auto (explicit overrides: llm=${OMNI_FLOW_LLM_CPU_AFFINITY:-none}, mm=${OMNI_FLOW_MM_CPU_AFFINITY:-none}, entry=${OMNI_FLOW_ENTRY_CPU_AFFINITY:-none}) ===="

exec bash omni_flow/deploy/launch/start.sh \
    --graph-config    "${GRAPH_CONFIG}"  \
    --resource-config "${RESOURCE_CONFIG}" \
    --config-path     "${CONFIG_PATH}" \
    --resource-group  decode_group \
    --redis-host      "${REDIS_HOST:-127.0.0.1}" \
    --redis-port      "${REDIS_PORT:-6379}" \
    --foreground \
    "$@" > "${LOG_FILE}" 2>&1
