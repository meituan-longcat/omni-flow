#!/bin/bash
set -eu

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
VARIANT="${1:-edge}"
if [[ "${VARIANT}" == "edge" || "${VARIANT}" == "nano" ]]; then shift || true; fi
PROFILE="${OMNI_FLOW_COSMOS_PROFILE:-all}"
case "${VARIANT}" in
  edge) MODEL_NAME=Cosmos3-Edge; REASONER_GRAPH=graph_reasoner_edge.py ;;
  nano) MODEL_NAME=Cosmos3-Nano; REASONER_GRAPH=graph_reasoner.py ;;
  *) echo "Usage: $0 [edge|nano] [launcher options...]" >&2; exit 2 ;;
esac

cd "${PROJECT_ROOT}"
export OMNI_FLOW_COSMOS_ROOT="${OMNI_FLOW_COSMOS_ROOT:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/models/nvidia}"
export OMNI_FLOW_MODEL_ROOT="${OMNI_FLOW_MODEL_ROOT:-${OMNI_FLOW_COSMOS_ROOT}/${MODEL_NAME}}"
export OMNI_FLOW_COSMOS_SGLANG_CONFIG="${OMNI_FLOW_COSMOS_SGLANG_CONFIG:-${SCRIPT_DIR}/sglang_config_${VARIANT}.json}"
export OMNI_FLOW_COSMOS_OUTPUT_DIR="${OMNI_FLOW_COSMOS_OUTPUT_DIR:-${SCRIPT_DIR}/output}"
export OMNI_FLOW_COSMOS_MAX_RUNNING_REQUESTS="${OMNI_FLOW_COSMOS_MAX_RUNNING_REQUESTS:-16}"
# Release CI submits every stage that shares this deployment concurrently.  The
# Inflight capacity is 32; backend request admission defaults to 16.
# Physical model batches remain constrained by token and memory budgets.
export OMNI_FLOW_COSMOS_MAX_INFLIGHT_REQUESTS="${OMNI_FLOW_COSMOS_MAX_INFLIGHT_REQUESTS:-32}"
export OMNI_FLOW_WEBUI_CONFIG="${OMNI_FLOW_WEBUI_CONFIG:-${SCRIPT_DIR}/webui/model_${VARIANT}.yaml}"
export OMNI_FLOW_SHM_PREFIX="${OMNI_FLOW_SHM_PREFIX:-/dev/shm/omni_flow_${USER}_cosmos3_${VARIANT}}"
export OMNI_FLOW_LOG_DIR="${OMNI_FLOW_LOG_DIR:-${HOME}/.omni-flow/log}"
export __OMNI_FLOW_SEND_TIMEOUT__="${__OMNI_FLOW_SEND_TIMEOUT__:-7200}"

for required in transformer/config.json transformer/diffusion_pytorch_model.safetensors.index.json vae/config.json vae/diffusion_pytorch_model.safetensors scheduler/scheduler_config.json text_tokenizer/tokenizer.json; do
  [[ -f "${OMNI_FLOW_MODEL_ROOT}/${required}" ]] || { echo "Missing checkpoint file: ${OMNI_FLOW_MODEL_ROOT}/${required}" >&2; exit 1; }
done
for required in model.safetensors.index.json vision_encoder/model.safetensors config.json tokenizer.json; do
  [[ -f "${OMNI_FLOW_MODEL_ROOT}/${required}" ]] || { echo "Missing Reasoner checkpoint file: ${OMNI_FLOW_MODEL_ROOT}/${required}" >&2; exit 1; }
done
[[ -f "${OMNI_FLOW_COSMOS_SGLANG_CONFIG}" ]] || { echo "Missing SGLang config: ${OMNI_FLOW_COSMOS_SGLANG_CONFIG}" >&2; exit 1; }
mkdir -p "${OMNI_FLOW_COSMOS_OUTPUT_DIR}" "${OMNI_FLOW_SHM_PREFIX}" "${OMNI_FLOW_LOG_DIR}"
source omni_flow/deploy/create_env.sh
LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/omni_flow_${VARIANT}.log}"

case "${PROFILE}" in
  all)
    GRAPH_ARGS=(
      --graph-config omni_flow/examples/cosmos3/graph_video.py
      --graph-config omni_flow/examples/cosmos3/graph_action.py
      --graph-config omni_flow/examples/cosmos3/graph_forward.py
      --graph-config "omni_flow/examples/cosmos3/${REASONER_GRAPH}"
    )
    RESOURCE_CONFIG=omni_flow/examples/cosmos3/resource.yaml
    ;;
  generator)
    GRAPH_ARGS=(
      --graph-config omni_flow/examples/cosmos3/graph_video.py
      --graph-config omni_flow/examples/cosmos3/graph_forward.py
    )
    RESOURCE_CONFIG=omni_flow/examples/cosmos3/resource_generator.yaml
    ;;
  action)
    GRAPH_ARGS=(--graph-config omni_flow/examples/cosmos3/graph_action_standalone.py)
    RESOURCE_CONFIG=omni_flow/examples/cosmos3/resource_action.yaml
    ;;
  reasoner)
    GRAPH_ARGS=(
      --graph-config omni_flow/examples/cosmos3/graph_entry.py
      --graph-config "omni_flow/examples/cosmos3/${REASONER_GRAPH}"
    )
    RESOURCE_CONFIG=omni_flow/examples/cosmos3/resource_reasoner.yaml
    ;;
  *) echo "Unsupported OMNI_FLOW_COSMOS_PROFILE: ${PROFILE}" >&2; exit 2 ;;
esac

exec bash omni_flow/deploy/launch/start.sh \
  "${GRAPH_ARGS[@]}" \
  --resource-config "${RESOURCE_CONFIG}" \
  --config-path omni_flow/examples/cosmos3/config.yaml \
  --resource-group cosmos3_group \
  --redis-host "${REDIS_HOST:-127.0.0.1}" --redis-port "${REDIS_PORT:-6379}" \
  --foreground "$@" >"${LOG_FILE}" 2>&1
