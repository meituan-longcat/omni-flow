#!/bin/bash
# ==============================================================================
# LlamaMoE-ASR NPU 启动入口 (omni-flow + sglang on NPU)
#
# 用法 (从 omni-flow 项目根目录执行)
# ---------------------------------
#   bash omni_flow/examples/llama_moe_asr/start_npu.sh                # 后台运行
#   bash omni_flow/examples/llama_moe_asr/start_npu.sh --foreground   # 前台调试
#   bash omni_flow/examples/llama_moe_asr/start_npu.sh --stop         # 停止
#   bash omni_flow/examples/llama_moe_asr/start_npu.sh --status       # 查看状态
#
# 前置条件
# --------
# - Ascend 910b NPU + cann toolkit 8.5/9.0 已安装 (run_npu_llama.sh 参考)
# - torch_npu 与 sglang npu 后端已在 sglangnpuenv 内编译好
# - Redis 已经在 localhost:6379 启动 (服务发现用)
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

case "${ASR_GRAPH_MODE:-stateless}" in
  history)
    GRAPH_CONFIG="omni_flow/examples/llama_moe_asr/graph_history.py"
    ;;
  stateless)
    GRAPH_CONFIG="omni_flow/examples/llama_moe_asr/graph.py"
    ;;
  *)
    echo "ASR_GRAPH_MODE must be 'history' or 'stateless'" >&2
    exit 2
    ;;
esac
RESOURCE_CONFIG="omni_flow/examples/llama_moe_asr/resource_npu.yaml"
CONFIG_PATH="omni_flow/examples/llama_moe_asr/config_npu.yaml"

# ── NPU 环境 (Ascend 910b) ─────────────────────────────────────────────
# 参考 omni-flow-asr/install.sh 与 run_npu_llama.sh; 这里只列必需变量
export ASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit}"
if [ -f "${ASCEND_TOOLKIT_HOME}/set_env.sh" ]; then
  source "${ASCEND_TOOLKIT_HOME}/set_env.sh"
fi
export ASCEND_NNAL_HOME="${ASCEND_NNAL_HOME:-/usr/local/Ascend/nnal}"
if [ -f "${ASCEND_NNAL_HOME}/atb/set_env.sh" ]; then
  source "${ASCEND_NNAL_HOME}/atb/set_env.sh"
fi

# Ascend HCCL / 通信参数
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=1800
# sglang 在 NPU 上需要 torch_npu 自动接管 torch.device("npu") 解析
export TORCH_NPU_PRELOAD="${TORCH_NPU_PRELOAD:-1}"

echo "==== 初始化 NPU + sglang 环境 ===="
# 优先使用 omni-flow-asr/sglangnpuenv (与 omni-flow-asr/install.sh 对齐)
NPU_VENV="${NPU_VENV:-${PROJECT_ROOT}/../sglangnpuenv}"
if [ -d "${NPU_VENV}" ]; then
  echo "==== activate ${NPU_VENV} ===="
  # shellcheck disable=SC1091
  source "${NPU_VENV}/bin/activate"
fi

# omni-flow 与 sglang 都加到 PYTHONPATH (sglang 在 omni-flow-asr 同级目录下)
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/../sglang/python:${PYTHONPATH}"

# ── 模型 / 日志路径 ────────────────────────────────────────────────────
: "${OMNI_FLOW_MODEL_ROOT:?set OMNI_FLOW_MODEL_ROOT to the Llama-MoE-ASR checkpoint directory}"
export OMNI_FLOW_MODEL_ROOT
export OMNI_FLOW_ARCHITECTURES="LlamaMoEASRForCausalLM"
export OMNI_FLOW_MODEL_NAME="llama-moe-asr"
export OMNI_FLOW_MODEL_HIDDEN_SIZE="${OMNI_FLOW_MODEL_HIDDEN_SIZE:-2048}"
export OMNI_FLOW_LOG_GENERATE_PROMPT="${OMNI_FLOW_LOG_GENERATE_PROMPT:-1}"

export OMNI_FLOW_SHM_PREFIX="${OMNI_FLOW_SHM_PREFIX:-/dev/shm/omni_flow_${USER}_asr}"
mkdir -p "${OMNI_FLOW_SHM_PREFIX}"

# NPU + NFS 的 Ray 并发与冷启动超时由 resource_npu.yaml 的 resources.ray
# 统一声明；launcher 不再读取旧的 OMNI_FLOW_* timeout 环境变量。

export SGLANG_NPU_PROFILE=1
export OMNI_FLOW_MERGE_ARRIVED_EOS=1

LOG_FILE="${LOG_FILE:-omni_flow/examples/llama_moe_asr/omni_flow_asr_npu.log}"
export OMNI_FLOW_DAEMON_LOG_FILE="${LOG_FILE}"
echo "==== 日志文件 ===="
echo "$(realpath -m "${LOG_FILE}")"

bash omni_flow/deploy/launch/start.sh \
    --graph-config    "${GRAPH_CONFIG}"  \
    --resource-config "${RESOURCE_CONFIG}" \
    --config-path     "${CONFIG_PATH}" \
    --resource-group  decode_group \
    --redis-host      "${REDIS_HOST:-127.0.0.1}" \
    --redis-port      "${REDIS_PORT:-6379}" \
    --foreground \
    "$@" > "${LOG_FILE}" 2>&1
