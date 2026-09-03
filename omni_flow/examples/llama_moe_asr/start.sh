#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

case "${ASR_GRAPH_MODE:-stateless}" in
  history)
    GRAPH_CONFIG="omni_flow/examples/llama_moe_asr/graph_history.py"
    CONFIG_PATH="omni_flow/examples/llama_moe_asr/config_history.yaml"
    ;;
  stateless)
    GRAPH_CONFIG="omni_flow/examples/llama_moe_asr/graph.py"
    CONFIG_PATH="omni_flow/examples/llama_moe_asr/config.yaml"
    ;;
  *)
    echo "ASR_GRAPH_MODE must be 'history' or 'stateless'" >&2
    exit 2
    ;;
esac

RESOURCE_CONFIG="omni_flow/examples/llama_moe_asr/resource.yaml"

source omni_flow/deploy/create_env.sh
: "${OMNI_FLOW_MODEL_ROOT:?set OMNI_FLOW_MODEL_ROOT to the Llama-MoE-ASR checkpoint directory}"
export OMNI_FLOW_MODEL_ROOT
export OMNI_FLOW_ARCHITECTURES="LlamaMoEASRForCausalLM"
export OMNI_FLOW_MODEL_NAME="llama-moe-asr"
export OMNI_FLOW_MODEL_HIDDEN_SIZE="${OMNI_FLOW_MODEL_HIDDEN_SIZE:-2048}"
export OMNI_FLOW_SHARED_WEIGHT="0"
export OMNI_FLOW_SHM_PREFIX="${OMNI_FLOW_SHM_PREFIX:-/dev/shm/omni_flow_${USER}_asr_gpu}"
mkdir -p "${OMNI_FLOW_SHM_PREFIX}"

LOG_FILE="${LOG_FILE:-omni_flow/examples/llama_moe_asr/omni_flow_asr_gpu_${ASR_GRAPH_MODE:-stateless}.log}"
export OMNI_FLOW_DAEMON_LOG_FILE="${LOG_FILE}"
echo "LOG_FILE: $(realpath -m "${LOG_FILE}")"
bash omni_flow/deploy/launch/start.sh \
  --graph-config "${GRAPH_CONFIG}" \
  --resource-config "${RESOURCE_CONFIG}" \
  --config-path "${CONFIG_PATH}" \
  --resource-group decode_group \
  --redis-host "${REDIS_HOST:-127.0.0.1}" \
  --redis-port "${REDIS_PORT:-6379}" \
  --foreground \
  "$@" > "${LOG_FILE}" 2>&1
