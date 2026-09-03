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

GRAPH_CONFIG="${GRAPH_CONFIG:-omni_flow/examples/deepseek_v2_llm_only/graph_pd_simple.py}"
RESOURCE_CONFIG="${RESOURCE_CONFIG:-omni_flow/examples/deepseek_v2_llm_only/resource_1node.yaml}"
CONFIG_PATH="${CONFIG_PATH:-omni_flow/examples/deepseek_v2_llm_only/config_simple.yaml}"

: "${OMNI_FLOW_MODEL_ROOT:?set OMNI_FLOW_MODEL_ROOT to the DeepSeek-V2 checkpoint directory}"
export OMNI_FLOW_MODEL_ROOT
# resource.yaml 里 disaggregation_ib_device: ${OMNI_FLOW_IB_DEVICE}，运行时由
# omni_flow/utils/config_utils.replace_yaml_with_envs 展开。
# 钉到 mlx5_7：跨子网测试中证实只有这块 NIC 在两台容器里都能 init 且 RDMA
# 出包正常（其它 mlx5_X 在容器里 ibv_open_device 失败，mooncake 自动 fallback
# 到 TCP transport 然后又因为 buffer 是 CUDA 显存导致静默 0 字节传输）。
# 两台机器若用了不同 NIC 就在各自机器上 export 覆盖。
export OMNI_FLOW_IB_DEVICE="${OMNI_FLOW_IB_DEVICE:-mlx5_7}"
echo "==== OMNI_FLOW_IB_DEVICE=${OMNI_FLOW_IB_DEVICE} ===="

# 从透传参数中提取 --resource-group 的值，用于构建默认日志文件名
# 同时识别 --debug / --dataflow 并设置日志级别 (剥离后不透传, 下游不认识)
#   --debug    : root logger 全部 DEBUG
#   --dataflow : 只把业务详细日志(omni_flow.dataflow.*)设为 DEBUG，框架 DEBUG 保持 INFO
_RESOURCE_GROUP=""
_args=("$@")
_passthrough=()
for (( _i=0; _i<${#_args[@]}; _i++ )); do
    if [[ "${_args[_i]}" == "--debug" ]]; then
        export OMNI_FLOW_LOG_LEVEL="DEBUG"
        continue
    fi
if [[ "${_args[_i]}" == "--dataflow" ]]; then
export OMNI_FLOW_DATAFLOW_LEVEL="DEBUG"
continue
fi
    _passthrough+=("${_args[_i]}")
    if [[ "${_args[_i]}" == "--resource-group" ]]; then
        _RESOURCE_GROUP="${_args[_i+1]}"
    elif [[ "${_args[_i]}" == --resource-group=* ]]; then
        _RESOURCE_GROUP="${_args[_i]#*=}"
    fi
done

echo "==== OMNI_FLOW_LOG_LEVEL=${OMNI_FLOW_LOG_LEVEL:-INFO} ===="
echo "==== OMNI_FLOW_DATAFLOW_LEVEL=${OMNI_FLOW_DATAFLOW_LEVEL:-<inherit>} ===="

if [[ -n "${_RESOURCE_GROUP}" ]]; then
    _DEFAULT_LOG="omni_flow/examples/deepseek_v2_llm_only/omni_flow_${_RESOURCE_GROUP}.log"
else
    _DEFAULT_LOG="omni_flow/examples/deepseek_v2_llm_only/omni_flow.log"
fi
LOG_FILE="${LOG_FILE:-${_DEFAULT_LOG}}"
export OMNI_FLOW_KV_PUBLISH_MODE="chunk"
echo "==== LOG_FILE=${LOG_FILE} (resource-group=${_RESOURCE_GROUP:-<none>}) ===="
exec bash omni_flow/deploy/launch/start.sh \
    --graph-config    "${GRAPH_CONFIG}"  \
    --resource-config "${RESOURCE_CONFIG}" \
    --config-path     "${CONFIG_PATH}" \
    --redis-host      "${REDIS_HOST:-127.0.0.1}" \
    --redis-port      "${REDIS_PORT:-6379}" \
    --foreground \
    "${_passthrough[@]}"  > "${LOG_FILE}" 2>&1
