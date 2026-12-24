#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"
source omni_flow/deploy/create_env.sh

export OMNI_FLOW_VLA_HTTP_PORT="${OMNI_FLOW_VLA_HTTP_PORT:-8182}"
export OMNI_FLOW_MODEL_ROOT="${OMNI_FLOW_MODEL_ROOT:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/models/moojink/openvla-7b-oft-finetuned-libero-goal}"
export OMNI_FLOW_OPENVLA_ASSETS="${OMNI_FLOW_OPENVLA_ASSETS:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/models/openvla/openvla-7b}"
export OMNI_FLOW_OPENVLA_OFT_SGLANG_CONFIG="${OMNI_FLOW_OPENVLA_OFT_SGLANG_CONFIG:-${SCRIPT_DIR}/sglang_config_oft.json}"
: "${OMNI_FLOW_MODEL_ROOT:?set the local OpenVLA-OFT checkpoint directory}"
: "${OMNI_FLOW_OPENVLA_ASSETS:?set the local OpenVLA architecture/tokenizer assets directory}"

test -f "${OMNI_FLOW_MODEL_ROOT}/model.safetensors.index.json" || {
  echo "missing OpenVLA-OFT checkpoint index: ${OMNI_FLOW_MODEL_ROOT}/model.safetensors.index.json" >&2
  exit 1
}
test -f "${OMNI_FLOW_MODEL_ROOT}/dataset_statistics.json" || {
  echo "missing OpenVLA-OFT dataset statistics: ${OMNI_FLOW_MODEL_ROOT}/dataset_statistics.json" >&2
  exit 1
}
test -f "${OMNI_FLOW_OPENVLA_ASSETS}/tokenizer.model" || {
  echo "missing OpenVLA tokenizer: ${OMNI_FLOW_OPENVLA_ASSETS}/tokenizer.model" >&2
  exit 1
}
test -f "${OMNI_FLOW_OPENVLA_OFT_SGLANG_CONFIG}" || {
  echo "missing OpenVLA-OFT SGLang config: ${OMNI_FLOW_OPENVLA_OFT_SGLANG_CONFIG}" >&2
  exit 1
}
export SGLANG_EXTERNAL_MODEL_PACKAGE="${SGLANG_EXTERNAL_MODEL_PACKAGE:-omni_flow.examples.openvla.role_impl.sglang_models}"
export OMNI_FLOW_SHM_PREFIX="${OMNI_FLOW_SHM_PREFIX:-/dev/shm/omni_flow_${USER}_openvla_oft}"
export OMNI_FLOW_WEBUI_CONFIG="${OMNI_FLOW_WEBUI_CONFIG:-${SCRIPT_DIR}/webui/model_oft.yaml}"
mkdir -p "${OMNI_FLOW_SHM_PREFIX}"

LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/omni_flow.log}"
exec bash omni_flow/deploy/launch/start.sh \
  --graph-config omni_flow/examples/openvla/graph_oft.py \
  --resource-config omni_flow/examples/openvla/resource_oft.yaml \
  --config-path omni_flow/examples/openvla/config_oft.yaml \
  --resource-group openvla_oft_group \
  --foreground \
  "$@" > "${LOG_FILE}" 2>&1
